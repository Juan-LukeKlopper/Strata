#include <strata/kernels/nemochonk_gdp.hpp>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

int main() {
    sycl::queue queue(sycl::gpu_selector_v);
    std::cout << queue.get_device().get_info<sycl::info::device::name>() << std::endl;
    constexpr int heads = 24, n = 5 * heads, count = heads * 64 * 128;
    std::mt19937 rng(10114);
    std::vector<float*> buffers;
    auto make = [&](int size) {
        auto p = sycl::malloc_shared<float>(size, queue);
        if (!p) throw std::bad_alloc();
        buffers.push_back(p);
        for (int i = 0; i < size; ++i) p[i] = std::uniform_real_distribution<float>(-1, 1)(rng);
        return p;
    };
    auto q = make(n*128), k = make(n*384), v = make(n*192), b = make(n*3), d = make(n);
    auto state = make(count), out = make(n*64);
    std::vector<double> ref(state, state+count), expected(n*64);
    for (int h = 0; h < n; ++h) {
        d[h] = std::abs(d[h]);
        for (int r = 0; r < 64; ++r) {
            auto s = ref.data() + (h%heads*64+r)*128;
            for (int i = 0; i < 128; ++i) s[i] *= d[h];
            for (int u = h*3; u < h*3+3; ++u) {
                auto key = k + u*128;
                double norm = 1e-6, dot = 0;
                for (int i = 0; i < 128; ++i) {
                    norm += double(key[i])*key[i];
                    dot += s[i]*key[i];
                }
                double step = (v[u*64+r] - dot/std::sqrt(norm))/(1+std::exp(-double(b[u])));
                for (int i = 0; i < 128; ++i) s[i] += step*key[i]/std::sqrt(norm);
            }
            double norm = 1e-6, dot = 0;
            for (int i = 0; i < 128; ++i) {
                double x = q[h*128+i];
                norm += x*x;
                dot += x*s[i];
            }
            expected[h*64+r] = dot/std::sqrt(norm*128);
        }
    }
    // Prefill followed by single-token decode, retaining the same state.
    strata::nemochonk::gdp(queue, 4, heads, q,k,v,b,d,state,out).wait_and_throw();
    constexpr int offset = 4*heads;
    strata::nemochonk::gdp(queue, 1, heads, q+128*offset,k+384*offset,v+192*offset,
                           b+3*offset,d+offset,state,out+64*offset).wait_and_throw();
    int errors = 0;
    for (int i = 0; i < count; ++i) errors += !(std::abs(ref[i]-state[i]) < 1e-5);
    for (int i = 0; i < n*64; ++i) errors += !(std::abs(expected[i]-out[i]) < 1e-5);
    for (auto p : buffers) sycl::free(p, queue);
    std::cout << errors << " mismatches\n";
    return errors != 0;
}
