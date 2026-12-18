#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <stdexcept>

namespace strata::nemochonk {

// GGUF type 39. Each byte pairs channels i and i+16 in one 32-value block.
inline float mxfp4(const uint8_t* row, size_t col) {
    const uint8_t* block = row + col / 32 * 17;
    const unsigned code = (block[1 + col % 16] >> (col % 32 < 16 ? 0 : 4)) & 15;
    constexpr float e2m1[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    const float x = (code & 8 ? -1.f : 1.f) * e2m1[code & 7];
    return sycl::ldexp(x, int(block[0]) - 127);
}

struct MoeShape {
    size_t width, shared, latent = 768, hidden = 4096, experts = 512;
    float scale = 3.16f, clamp = 16.f, eps = 1e-5f;
    bool score_bias = true;
};
struct MoeWeights {
    const float *gate, *bias, *reduce, *expand, *norm, *shared_up, *shared_down;
};
struct ExpertMatrices {
    const uint8_t *up, *down;
};
struct Routes {
    int id[10];
    float weight[10];
};

inline float squared_relu(float x, float limit) {
    const float y = limit * sycl::tanh(sycl::fmax(x, 0.f) / limit);
    return y * y;
}

// In-order USM queue, matrices stored [out, in]. Zero clamp disables activation.
inline sycl::event project(sycl::queue& queue, const float* x, const float* matrix,
                           size_t in, size_t out, float* y, float clamp = 0, bool add = false) {
    return queue.parallel_for(sycl::nd_range<1>(out * 128, 128), [=](sycl::nd_item<1> it) {
        size_t row = it.get_group_linear_id();
        float sum = 0;
        for (size_t i = it.get_local_linear_id(); i < in; i += 128)
            sum += x[i] * matrix[row * in + i];
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        if (it.get_local_linear_id() == 0) {
            if (clamp > 0) sum = squared_relu(sum, clamp);
            y[row] = add ? y[row] + sum : sum;
        }
    });
}

inline sycl::event dense_ffn(sycl::queue& queue, const float* x, const float* up, const float* down,
                             size_t width, size_t hidden, float* tmp, float* out, float clamp = 16) {
    if (!queue.is_in_order()) throw std::invalid_argument("dense_ffn needs an in-order queue");
    project(queue, x, up, width, hidden, tmp, clamp);
    return project(queue, tmp, down, hidden, width, out);
}

inline sycl::event select_routes(sycl::queue& queue, MoeShape s, const float* logits,
                                 const float* bias, Routes* routes) {
    if (s.experts < 10) throw std::invalid_argument("NemoChonk requires at least 10 experts");
    return queue.single_task([=] {
        float keys[10];
        for (size_t i = 0; i < s.experts; ++i) {
            const float score = 1.f / (1.f + sycl::exp(-logits[i]));
            const float key = (s.score_bias ? score : logits[i]) + (bias ? bias[i] : 0.f);
            int pos = i < 10 ? int(i) : 10;
            while (pos && keys[pos-1] < key) {
                if (pos < 10) {
                    keys[pos] = keys[pos-1];
                    routes->id[pos] = routes->id[pos-1];
                    routes->weight[pos] = routes->weight[pos-1];
                }
                --pos;
            }
            if (pos < 10) {
                keys[pos] = key;
                routes->id[pos] = int(i);
                routes->weight[pos] = score;
            }
        }
        float total = 0;
        for (float v : routes->weight) total += v;
        for (float& v : routes->weight) v *= total > 0 ? s.scale / total : 0.f;
    });
}

inline size_t moe_scratch_floats(MoeShape s) {
    return s.experts + s.shared + 12 * s.latent + 10 * s.hidden;
}

// Inputs are normalized residuals. stage receives the selected IDs on the host
// and returns a USM array of ten matrix pairs in that order. It can enqueue
// copies on queue, so only active weights have to fit on the device.
template<class Stage>
sycl::event shortcut_moe(sycl::queue& queue, MoeShape s, MoeWeights w, const float* before,
                         const float* after, float* scratch, Routes* routes, Stage stage, float* out) {
    if (!queue.is_in_order() || s.latent % 32 || s.hidden % 32 || s.experts < 10)
        throw std::invalid_argument("invalid NemoChonk queue or expert shape");
    auto latent = scratch + s.experts;
    auto tmp = latent + s.latent;
    auto hidden = tmp + s.shared;
    auto results = hidden + 10 * s.hidden;
    auto normed = results + 10 * s.latent;
    project(queue, before, w.gate, s.width, s.experts, scratch);
    select_routes(queue, s, scratch, w.bias, routes);
    Routes host;
    queue.memcpy(&host, routes, sizeof(host)).wait_and_throw();
    project(queue, before, w.reduce, s.width, s.latent, latent);
    dense_ffn(queue, after, w.shared_up, w.shared_down, s.width, s.shared, tmp, out, s.clamp);
    const ExpertMatrices* selected = stage(host);
    for (bool up : {true, false}) {
        size_t rows = up ? s.hidden : s.latent;
        size_t cols = up ? s.latent : s.hidden;
        queue.parallel_for(sycl::nd_range<1>(10 * rows * 128, 128), [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_group_linear_id(), expert = idx / rows;
            const auto pair = selected[expert];
            const auto row = (up ? pair.up : pair.down) + idx % rows * (cols / 32) * 17;
            const auto x = up ? latent : hidden + expert * cols;
            float dot = 0;
            for (size_t i = it.get_local_linear_id(); i < cols; i += 128)
                dot += mxfp4(row, i) * x[i];
            dot = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
            if (it.get_local_linear_id() == 0) {
                if (up) hidden[idx] = squared_relu(dot, s.clamp);
                else results[idx] = routes->weight[expert] * dot;
            }
        });
    }
    queue.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) {
        float squares = 0;
        for (size_t i = it.get_local_linear_id(); i < s.latent; i += 128) {
            float sum = 0;
            for (size_t e = 0; e < 10; ++e) sum += results[e * s.latent + i];
            normed[i] = sum;
            squares += sum * sum;
        }
        squares = sycl::reduce_over_group(it.get_group(), squares, sycl::plus<float>());
        const float scale = sycl::rsqrt(squares / s.latent + s.eps);
        for (size_t i = it.get_local_linear_id(); i < s.latent; i += 128)
            normed[i] *= scale * w.norm[i];
    });
    return project(queue, normed, w.expand, s.latent, s.width, out, 0, true);
}
}
