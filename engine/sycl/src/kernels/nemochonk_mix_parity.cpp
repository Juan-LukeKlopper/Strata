#include <strata/kernels/nemochonk_mix.hpp>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

int main() {
    using namespace strata::nemochonk;
    sycl::queue q(sycl::gpu_selector_v);
    std::cout << q.get_device().get_info<sycl::info::device::name>() << '\n';
    constexpr size_t width = 3072, heads = 24, tokens = 5, n = width * tokens;
    std::vector<float*> buffers;
    std::mt19937 gen(10114);
    auto make = [&](size_t size) {
        auto p = sycl::malloc_shared<float>(size, q);
        if (!p) throw std::bad_alloc();
        buffers.push_back(p);
        for (size_t i = 0; i < size; ++i) p[i] = std::uniform_real_distribution<float>(-1, 1)(gen);
        return p;
    };
    size_t errors = 0;
    auto check = [&](float actual, double expected) {
        if (!(std::abs(actual - expected) <= 1e-5 * (1 + std::abs(expected)))) {
            if (!errors) std::cerr << actual << " expected " << expected << '\n';
            ++errors;
        }
    };
    auto sigmoid = [](double x) { return 1 / (1 + std::exp(-x)); };
    auto x = make(n), y = make(n), extra = make(n), streams = make(n * 3), norm = make(width);
    auto read = make(3), write = make(3), retain = make(3), out = make(n);
    wide_init(q, tokens, width, x, streams).wait_and_throw();
    wide_write(q, tokens, width, streams, write, retain, y, extra).wait_and_throw();
    wide_read(q, tokens, width, streams, read, norm, out).wait_and_throw();
    for (size_t t = 0; t < tokens; ++t) {
        std::vector<double> mix(width);
        double ss = 0;
        for (size_t j = 0; j < width; ++j) {
            const size_t i = t * width + j;
            for (size_t r = 0; r < 3; ++r) {
                double s = x[i] * (.9 + .1 * sigmoid(retain[r])) + 2 * sigmoid(write[r]) * (y[i] + extra[i]);
                check(streams[(3*t+r)*width+j], s);
                mix[j] += sigmoid(read[r]) * s;
            }
            ss += mix[j] * mix[j];
        }
        for (size_t j = 0; j < width; ++j)
            check(out[t*width+j], norm[j] * mix[j] / std::sqrt(ss / width + 1e-5));
    }
    auto w = make(width*4), state = make(width*3);
    std::vector<float> initial(state, state+width*3);
    gdp_conv(q, tokens-1, width, x, w, state, out).wait_and_throw();
    gdp_conv(q, 1, width, x+n-width, w, state, out+n-width).wait_and_throw();
    for (size_t c = 0; c < width; ++c) {
        for (size_t t = 0; t < tokens; ++t) {
            double sum = 0;
            for (size_t k = 0; k < 4; ++k)
                sum += w[c*4+k] * (t+k < 3 ? initial[c*3+t+k] : x[(t+k-3)*width+c]);
            check(out[t*width+c], sum * sigmoid(sum));
        }
        for (size_t k = 0; k < 3; ++k) check(state[c*3+k], x[(tokens-3+k)*width+c]);
    }
    auto raw = make(tokens*heads), bias = make(heads), log_a = make(heads);
    raw[0] = 100;
    raw[1] = -100;
    gdp_decay(q, tokens, heads, raw, log_a, bias, out).wait_and_throw();
    for (size_t i = 0; i < tokens*heads; ++i) {
        const double v = raw[i] + bias[i%heads];
        check(out[i], std::pow(1 + std::exp(v), -std::exp(double(log_a[i%heads]))));
    }
    gdp_gate(q, tokens, heads, x, y, norm, out).wait_and_throw();
    for (size_t h = 0; h < tokens*heads; ++h) {
        double ss = 0, gated[64];
        for (size_t j = 0; j < 64; ++j) {
            const size_t i = h*64+j;
            gated[j] = x[i] * y[i] * sigmoid(y[i]);
            ss += gated[j] * gated[j];
        }
        for (size_t j = 0; j < 64; ++j)
            check(out[h*64+j], gated[j] * norm[(h%heads)*64+j] / std::sqrt(ss/64 + 1e-5));
    }
    for (auto p : buffers) sycl::free(p, q);
    std::cout << errors << " mismatches\n";
    return errors != 0;
}
