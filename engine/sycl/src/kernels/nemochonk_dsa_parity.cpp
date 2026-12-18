#include <strata/kernels/nemochonk_dsa.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

int main() {
    sycl::queue queue(sycl::gpu_selector_v);
    std::cout << queue.get_device().get_info<sycl::info::device::name>() << std::endl;
    constexpr int tokens = 3, length = 2065;
    std::vector<void*> memory;
    std::mt19937 rng(10114);
    auto make = [&](int size, auto type) {
        auto ptr = sycl::malloc_shared<decltype(type)>(size, queue);
        if (!ptr) throw std::bad_alloc();
        memory.push_back(ptr);
        for (int i = 0; i < size; ++i) ptr[i] = std::uniform_real_distribution<float>(-1, 1)(rng);
        return ptr;
    };
    auto iq = make(tokens*512, 0.f), w = make(tokens*4, 0.f);
    auto ik = make(length*128, sycl::half{});
    auto scores = make(tokens*length, 0.f);
    auto ids = make(tokens*2048, 0);
    auto q = make(tokens*4096, 0.f), output = make(tokens*4096, 0.f);
    auto k = make(length*256, sycl::half{}), v = make(length*256, sycl::half{});
    auto logits = make(tokens*16*2048, 0.f);
    std::fill(w+8, w+12, 0.f);
    int errors = 0;
    for (int past : {0, 2046, length-tokens}) {
        bool sparse = past + tokens > 2048;
        if (sparse)
            strata::nemochonk::dsa_index(queue, tokens, past, iq, w, ik, scores, ids).wait_and_throw();
        strata::nemochonk::mqa(queue, tokens, past, q, k, v, sparse ? ids : nullptr,
                               logits, output).wait_and_throw();
        for (int t = 0; t < tokens; ++t) {
            const int n = past+t+1;
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            if (sparse) {
                std::vector<double> score(n);
                for (int j = 0; j < n; ++j) {
                    for (int h = t*4; h < t*4+4; ++h) {
                        double dot = 0;
                        for (int i = 0; i < 128; ++i)
                            dot += double(iq[h*128+i])*float(ik[j*128+i]);
                        score[j] += std::max(dot, 0.)*w[h]/std::sqrt(512.);
                    }
                    errors += !(std::abs(score[j]-scores[t*(past+tokens)+j]) < 2e-6);
                }
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a]>score[b]; });
                order.resize(std::min(2048,n));
                std::sort(order.begin(), order.end());
                auto p = ids+t*2048;
                std::vector<int> actual(p,p+order.size());
                std::sort(actual.begin(), actual.end());
                errors += actual != order;
            }
            for (int h = t*16; h < t*16+16; ++h) {
                std::vector<double> logit(n);
                double maximum = -INFINITY;
                for (int j : order) {
                    for (int i = 0; i < 256; ++i)
                        logit[j] += double(q[h*256+i])*float(k[j*256+i])/16;
                    maximum = std::max(maximum, logit[j]);
                }
                double sum = 0, ref[256] = {};
                for (int j : order) {
                    double weight = std::exp(logit[j]-maximum);
                    sum += weight;
                    for (int i = 0; i < 256; ++i) ref[i] += weight*float(v[j*256+i]);
                }
                for (int i = 0; i < 256; ++i)
                    errors += !(std::abs(ref[i]/sum-output[h*256+i]) < 1e-5);
            }
        }
    }
    for (auto p : memory) sycl::free(p, queue);
    std::cout << errors << " mismatches\n";
    return errors != 0;
}
