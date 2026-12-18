#include <strata/kernels/nemochonk_vision.hpp>
#include <cmath>
#include <iostream>

// Tiny one-head encoder with identity projections and one patch per pixel.
// Compare against explicit double-precision attention and a scalar forward pass.
int main() {
    using namespace strata::nemochonk::vision;
    sycl::queue queue(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::cout << queue.get_device().get_info<sycl::info::device::name>() << '\n';
    auto rgb = sycl::malloc_shared<float>(160, queue);
    if (!rgb) throw std::bad_alloc();
    auto patch = rgb+24, id = patch+12, scale = id+16, merge = scale+4, out = merge+64;
    std::fill(rgb, rgb+160, 0.f);
    for (int i = 0; i < 24; ++i) rgb[i] = std::sin(i+.3);
    patch[0] = patch[4] = patch[8] = patch[11] = 1;
    for (int i = 0; i < 4; ++i) scale[i] = id[5*i] = merge[21*i] = 1;
    Weights weights{patch, scale, scale, merge, id, id, scale};
    Block layer{scale, id, id, id, id, scale, id, id, id};
    Config config{1,4,1,4,1,4};
    size_t count = encode(queue, config, weights, [&](size_t) { return layer; }, rgb, 4, 2, out);
    int errors = count != 3;
    uint8_t pixel[] = {255,0,128};
    auto image = preprocess(pixel, 1, 1);
    errors += image.height != 28 || image.width != 28;
    for (size_t i = 0; i < image.chw.size(); ++i) {
        double reference[] = {(1-.48145467)/.26862955, -.45782751/.26130259, (128./255-.40821072)/.27577710};
        errors += !(std::abs(image.chw[i]-reference[i/784]) < 1e-5);
    }
    auto normalize = [](double* row) {
        double sum = 0;
        for (int j = 0; j < 4; ++j) sum += row[j]*row[j];
        for (int j = 0; j < 4; ++j) row[j] /= std::sqrt(sum/4+1e-5);
    };
    double x[8][4], v[8][4], rotated[8][4];
    for (int t = 0; t < 8; ++t) {
        for (int j = 0; j < 4; ++j) x[t][j] = rgb[8*std::min(j,2)+t];
        normalize(x[t]);
        std::copy_n(x[t], 4, v[t]);
        normalize(v[t]);
        for (int i : {0,2}) {
            double angle = i ? .01*(t%2) : t/2;
            rotated[t][i] = std::cos(angle)*v[t][i] - std::sin(angle)*v[t][i+1];
            rotated[t][i+1] = std::sin(angle)*v[t][i] + std::cos(angle)*v[t][i+1];
        }
    }
    for (int t = 0; t < 8; ++t) {
        double acc[4]{}, sum = 0;
        for (int s = 0; s < 8; ++s) {
            double dot = 0;
            for (int j = 0; j < 4; ++j) dot += rotated[t][j]*rotated[s][j];
            double w = std::exp(dot/2);
            sum += w;
            for (int j = 0; j < 4; ++j) acc[j] += w*v[s][j];
        }
        for (int j = 0; j < 4; ++j) acc[j] = (x[t][j] += acc[j]/sum);
        normalize(acc);
        for (int j = 0; j < 4; ++j) x[t][j] += acc[j]*acc[j]/(1+std::exp(-acc[j]));
        normalize(x[t]);
    }
    for (int i = 0; i < 12; ++i) {
        double a = x[(i/8)*4+i%4][i%4];
        double expected = i/4 == 1 ? 1 : .5*a*(1+std::erf(a/std::sqrt(2.)));
        errors += !(std::abs(expected-out[i]) < 2e-5);
    }
    sycl::free(rgb, queue);
    std::cout << errors << " mismatches\n";
    return errors != 0;
}
