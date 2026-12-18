#pragma once
#include <sycl/sycl.hpp>
#include <algorithm>
#include <stdexcept>
#include <memory>
#include <limits>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::nemochonk::vision {
struct Config {
    size_t patch = 14, dim = 2048, heads = 16, ffn = 6144, layers = 30, projection = 3072;
    float eps = 1e-5f, theta = 10000.f;
};

struct Image {
    size_t height, width;
    std::vector<float> chw;
};

// Interleaved RGB8 to planar normalized floats. Bicubic interpolation uses
// half-pixel centers and replicated border pixels, with no output clipping.
inline Image preprocess(const uint8_t* rgb, int height, int width, size_t patch = 14,
                        size_t longest = 1540) {
    if (!rgb || height <= 0 || width <= 0 || !patch || patch > longest || longest > 16384)
        throw std::invalid_argument("Invalid Pixtral image dimensions");
    const double scale = std::min(1., double(longest)/std::max(height,width));
    auto align = [&](int n) {
        size_t v = std::max(size_t(1), size_t(std::nearbyint(n*scale)));
        return ((v-1)/(2*patch)+1)*2*patch;
    };
    Image image{align(height), align(width), {}};
    image.chw.resize(3*image.height*image.width);
    struct Axis { size_t index[4]; double weight[4]; };
    auto taps = [](int original, size_t resized) {
        std::vector<Axis> result(resized);
        for (size_t i = 0; i < resized; ++i) {
            double center = (double(i)+.5)*original/resized-.5;
            for (int j = 0; j < 4; ++j) {
                double p = std::floor(center) + j - 1;
                double x = std::abs(p-center);
                result[i].index[j] = size_t(std::clamp(p, 0., double(original-1)));
                result[i].weight[j] = x < 1 ? 1+x*x*(1.25*x-2.25) : -.75*(x-1)*(x-2)*(x-2);
            }
        }
        return result;
    };
    auto tx = taps(width,image.width), ty = taps(height,image.height);
    constexpr double mean[] = {.48145467, .45782751, .40821072};
    constexpr double sigma[] = {.26862955, .26130259, .27577710};
    for (size_t c = 0; c < 3; ++c)
        for (size_t y = 0; y < image.height; ++y)
            for (size_t x = 0; x < image.width; ++x) {
                double value = 0;
                for (int j = 0; j < 4; ++j)
                    for (int i = 0; i < 4; ++i) {
                        size_t k = ty[y].index[j]*width + tx[x].index[i];
                        value += rgb[3*k+c] * tx[x].weight[i] * ty[y].weight[j];
                    }
                image.chw[(c*image.height+y)*image.width+x] = float((value/255.-mean[c])/sigma[c]);
            }
    return image;
}

// All matrices stored [output,input], all pointers device-accessible FP32.
struct Weights {
    const float *patch, *pre_norm, *input_norm, *merger, *first, *second;
    const float* line_break = nullptr;
};
struct Block {
    const float *ln1, *query, *key, *value, *output, *ln2, *gate, *up, *down;
};

inline void rms(sycl::queue& q, size_t rows, size_t dim, float eps,
                const float* x, const float* scale, float* y) {
    q.parallel_for(sycl::nd_range<1>(rows * 128, 128), [=](sycl::nd_item<1> it) {
        size_t offset = it.get_group_linear_id() * dim;
        float sum = 0;
        for (size_t i = it.get_local_linear_id(); i < dim; i += 128)
            sum += x[offset+i] * x[offset+i];
        float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / dim + eps);
        for (size_t i = it.get_local_linear_id(); i < dim; i += 128)
            y[offset+i] = x[offset+i] * inv * scale[i];
    });
}

inline void linear(sycl::queue& q, size_t rows, size_t in, size_t out,
                   const float* x, const float* w, float* y, bool add = false) {
    q.parallel_for(sycl::nd_range<1>(rows * out * 32, 32), [=](sycl::nd_item<1> it) {
        size_t i = it.get_group_linear_id();
        float v = 0;
        for (size_t k = it.get_local_linear_id(); k < in; k += 32)
            v += x[i/out * in+k] * w[i%out * in+k];
        v = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
        if (!it.get_local_linear_id()) y[i] = add ? y[i] + v : v;
    });
}

// Bidirectional attention. Streaming softmax avoids a quadratic scratch buffer.
inline void attention(sycl::queue& q, size_t n, size_t cols, size_t d, size_t hd,
                      float theta, float* query, float* key, const float* value, float* out) {
    q.parallel_for(sycl::range<1>(n*d/2), [=](sycl::id<1> id) {
        size_t i = 2*id[0], pair = (i%hd)/2, token = i/d;
        bool horizontal = pair >= hd/4;
        float pos = float(horizontal ? token%cols : token/cols);
        float angle = pos * sycl::pow(theta, -float(4*(pair%(hd/4)) + 2*horizontal)/hd);
        float c = sycl::cos(angle), s = sycl::sin(angle);
        for (int j = 0; j < 2; ++j) {
            auto v = (j ? key : query) + i;
            float a = v[0], b = v[1];
            v[0] = c*a - s*b;
            v[1] = s*a + c*b;
        }
    });
    q.parallel_for(sycl::nd_range<1>(n*d, hd), [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_linear_id();
        float peak = -std::numeric_limits<float>::infinity(), sum = 0, acc = 0;
        for (size_t j = i%d; j < n*d; j += d) {
            float dot = sycl::reduce_over_group(it.get_group(), query[i]*key[j], sycl::plus<float>());
            float score = dot * sycl::rsqrt(float(hd));
            float next = sycl::fmax(score, peak);
            float old = sycl::exp(peak-next), p = sycl::exp(score-next);
            acc = old*acc + p*value[j];
            sum = old*sum + p;
            peak = next;
        }
        out[i] = acc/sum;
    });
}

// Input normalized RGB [3,height,width], aligned to 2x2 patch groups.
// Output [rows*cols/4 + (line_break ? rows/2-1 : 0),projection] where rows
// and cols count patches. load(index) returns a Block valid until next load.
template<class Loader>
size_t encode(sycl::queue& q, Config cfg, Weights w, Loader load,
              const float* rgb, size_t height, size_t width, float* out) {
    const size_t p = cfg.patch, d = cfg.dim, f = cfg.ffn, z = cfg.projection;
    if (!q.is_in_order() || !height || !width || !p || !d || !z || !f || !cfg.heads ||
        height%p || width%p || (height/p)%2 || (width/p)%2 || d%cfg.heads ||
        (d/cfg.heads)%4 || d/cfg.heads > 128)
        throw std::invalid_argument("Pixtral requires aligned dimensions and an in-order queue");
    const size_t rows = height/p, cols = width/p, n = rows*cols, m = n/4;
    const size_t cap = std::max({n*d, n*3*p*p, n*f, m*z});
    auto release = [&](float* ptr) { q.wait(); sycl::free(ptr, q); };
    std::unique_ptr<float, decltype(release)> scratch(sycl::malloc_device<float>(4*n*d+2*cap, q), release);
    if (!scratch) throw std::bad_alloc();
    float *x = scratch.get(), *tmp = x+n*d, *key = tmp+n*d, *value = key+n*d;
    float *a = value+n*d, *b = a+cap;
    q.parallel_for(sycl::range<1>(n*3*p*p), [=](sycl::id<1> id) {
        size_t i = id[0], t = i/(3*p*p);
        a[i] = rgb[i/(p*p)%3*height*width + (t/cols*p+i/p%p)*width + t%cols*p+i%p];
    });
    linear(q, n, 3*p*p, d, a, w.patch, x);
    rms(q, n, d, cfg.eps, x, w.pre_norm, x);
    for (size_t l = 0; l < cfg.layers; ++l) {
        const Block block = load(l);
        rms(q, n, d, cfg.eps, x, block.ln1, tmp);
        linear(q, n, d, d, tmp, block.query, a);
        linear(q, n, d, d, tmp, block.key, key);
        linear(q, n, d, d, tmp, block.value, value);
        attention(q, n, cols, d, d/cfg.heads, cfg.theta, a, key, value, tmp);
        linear(q, n, d, d, tmp, block.output, x, true);
        rms(q, n, d, cfg.eps, x, block.ln2, tmp);
        linear(q, n, d, f, tmp, block.gate, a);
        linear(q, n, d, f, tmp, block.up, b);
        q.parallel_for(sycl::range<1>(n*f), [=](sycl::id<1> i) {
            a[i] = a[i]*b[i]/(1.f + sycl::exp(-a[i]));
        });
        linear(q, n, f, d, a, block.down, x, true);
        q.wait_and_throw();
    }
    rms(q, n, d, cfg.eps, x, w.input_norm, tmp);
    q.parallel_for(sycl::range<1>(n*d), [=](sycl::id<1> id) {
        size_t i = id[0], t = i/(4*d);
        size_t row = t/(cols/2)*2 + i/2%2, col = t%(cols/2)*2 + i%2;
        a[i] = tmp[(row*cols+col)*d+i/4%d];
    });
    linear(q, m, 4*d, d, a, w.merger, tmp);
    linear(q, m, d, z, tmp, w.first, b);
    q.parallel_for(sycl::range<1>(m*z), [=](sycl::id<1> i) {
        b[i] *= .5f * (1.f + sycl::erf(b[i]*.7071067811865475f));
    });
    linear(q, m, z, z, b, w.second, a);
    size_t count = m + (w.line_break ? rows/2-1 : 0);
    q.parallel_for(sycl::range<1>(count*z), [=](sycl::id<1> id) {
        size_t i = id[0], row_size = cols/2 + (w.line_break != nullptr);
        size_t t = i/z;
        out[i] = t%row_size == cols/2 ? w.line_break[i%z] :
                 a[i - (w.line_break ? t/row_size*z : 0)];
    }).wait_and_throw();
    return count;
}
}
