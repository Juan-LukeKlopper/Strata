#pragma once
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>

namespace strata::nemochonk {
// NemoChonk Nano post-projection index queries [tokens,4,128], weights
// [tokens,4], and normalized key cache [past+tokens,128]. The caller
// populates the cache before submission. Scores are [tokens,past+tokens].
// ids has stride 2048; only min(2048,past+t+1) entries are written.
template<class T>
inline sycl::event dsa_index(sycl::queue& queue, size_t tokens, size_t past,
                             const float* q, const float* weights, const T* cache,
                             float* scores, int* ids) {
    const size_t stride = past + tokens;
    auto scored = queue.parallel_for(sycl::nd_range<1>(tokens * stride * 128, 128),
                                    [=](sycl::nd_item<1> item) {
        const size_t row = item.get_group_linear_id();
        const size_t t = row / stride, j = row % stride;
        if (j > past + t) return;
        const size_t i = item.get_local_linear_id();
        const float key = float(cache[j * 128 + i]);
        float score = 0;
        for (size_t h = t * 4; h < t * 4 + 4; ++h) {
            float dot = sycl::reduce_over_group(item.get_group(), key * q[h * 128 + i],
                                                sycl::plus<float>());
            score += weights[h] * sycl::fmax(dot, 0.f);
        }
        if (!i) scores[row] = score * 0.04419417382415922f; // 1/sqrt(512)
    });
    return queue.parallel_for(sycl::nd_range<1>(tokens * 128, 128), scored,
                              [=](sycl::nd_item<1> item) {
        auto group = item.get_group();
        const size_t lane = item.get_local_linear_id(), t = item.get_group_linear_id();
        const size_t n = past + t + 1;
        auto out = ids + t * 2048;
        if (n <= 2048) {
            for (size_t i = lane; i < n; i += 128) out[i] = int(i);
            return;
        }
        // Find the 2048th largest score by binary search on ordered IEEE bits.
        // Break ties by earliest position, including a fully zero indexer.
        auto rank = [=](size_t j) {
            float x = scores[t * stride + j];
            uint32_t u = sycl::bit_cast<uint32_t>(x == 0 ? 0.f : x);
            return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
        };
        uint32_t threshold = 0;
        for (uint32_t bit = 1u << 31; bit; bit >>= 1) {
            unsigned count = 0;
            for (size_t j = lane; j < n; j += 128) count += rank(j) >= (threshold | bit);
            if (sycl::reduce_over_group(group, count, sycl::plus<unsigned>()) >= 2048)
                threshold |= bit;
        }
        unsigned written = 0;
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t base = 0; base < n && written < 2048; base += 128) {
                const size_t j = base + lane;
                unsigned take = j < n && (pass ? rank(j) == threshold : rank(j) > threshold);
                unsigned dest = written + sycl::exclusive_scan_over_group(group, take, sycl::plus<unsigned>());
                if (take && dest < 2048) out[dest] = int(j);
                written += sycl::reduce_over_group(group, take, sycl::plus<unsigned>());
            }
        }
    });
}

// One shared K/V head [past+tokens,256], queries and output [tokens,16,256].
// Scratch [tokens,16,2048]. ids may be null for a dense prefix <= 2048.
// Submit after dsa_index on the same in-order queue, or wait for its event.
template<class T>
inline sycl::event mqa(sycl::queue& queue, size_t tokens, size_t past,
                       const float* q, const T* key, const T* value, const int* ids,
                       float* logits, float* output) {
    const size_t width = sycl::min(size_t(2048), past + tokens);
    auto dots = queue.parallel_for(sycl::nd_range<1>(tokens * 16 * width * 128, 128),
                                  [=](sycl::nd_item<1> item) {
        const size_t row = item.get_group_linear_id() / width, t = row / 16;
        const size_t j = item.get_group_linear_id() % width;
        if (j > past + t) return;
        const size_t pos = ids ? size_t(ids[2048 * t + j]) : j;
        const size_t i = item.get_local_linear_id();
        const float dot = q[row * 256 + i] * float(key[pos * 256 + i])
                        + q[row * 256 + i + 128] * float(key[pos * 256 + i + 128]);
        const float total = sycl::reduce_over_group(item.get_group(), dot, sycl::plus<float>());
        if (!i) logits[row * 2048 + j] = total / 16.f;
    });
    auto normalized = queue.parallel_for(sycl::nd_range<1>(tokens * 16 * 128, 128), dots,
                                        [=](sycl::nd_item<1> item) {
        const size_t row = item.get_group_linear_id(), lane = item.get_local_linear_id();
        const size_t n = sycl::min(width, past + row / 16 + 1);
        auto p = logits + row * 2048;
        float maximum = -INFINITY;
        for (size_t j = lane; j < n; j += 128) maximum = sycl::fmax(maximum, p[j]);
        maximum = sycl::reduce_over_group(item.get_group(), maximum, sycl::maximum<float>());
        float sum = 0;
        for (size_t j = lane; j < n; j += 128) {
            p[j] = sycl::exp(p[j] - maximum);
            sum += p[j];
        }
        sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
        for (size_t j = lane; j < n; j += 128) p[j] /= sum;
    });
    return queue.parallel_for(sycl::range<1>(tokens * 16 * 256), normalized, [=](sycl::id<1> id) {
        const size_t i = id[0], row = i / 256, t = row / 16;
        const size_t n = sycl::min(width, past + t + 1);
        float sum = 0;
        for (size_t j = 0; j < n; ++j) {
            const size_t pos = ids ? size_t(ids[2048 * t + j]) : j;
            sum += logits[row * 2048 + j] * float(value[pos * 256 + i % 256]);
        }
        output[i] = sum;
    });
}
}
