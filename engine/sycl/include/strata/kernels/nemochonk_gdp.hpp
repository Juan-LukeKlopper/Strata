#pragma once
#include <sycl/sycl.hpp>

namespace strata::nemochonk {
// Post-convolution tensors in token, head, channel order. K, V and beta
// have three consecutive updates per head. Decay is already exponentiated.
// State is [heads,64,128]. Submit on an in-order queue or wait on the event.
inline sycl::event gdp(sycl::queue& queue, size_t tokens, size_t heads,
                       const float* query, const float* key, const float* value,
                       const float* beta_logits, const float* decay,
                       float* state, float* output) {
    // Each group owns one state row for the entire chunk.
    return queue.parallel_for(sycl::nd_range<1>(heads * 64 * 128, 128), [=](sycl::nd_item<1> item) {
        const auto group = item.get_group();
        const size_t row = item.get_group_linear_id();
        const size_t channel = item.get_local_linear_id();
        const size_t index = row * 128 + channel;
        float s = state[index];
        for (size_t t = 0; t < tokens; ++t) {
            const size_t h = t * heads + row / 64;
            s *= decay[h];
            for (size_t step = 0; step < 3; ++step) {
                const size_t u = 3 * h + step;
                float k = key[128 * u + channel];
                k *= sycl::rsqrt(sycl::reduce_over_group(group, k * k, sycl::plus<float>()) + 1e-6f);
                const float old = sycl::reduce_over_group(group, s * k, sycl::plus<float>());
                const float delta = (value[64 * u + row % 64] - old) / (1.f + sycl::exp(-beta_logits[u]));
                s = sycl::fma(k, delta, s);
            }
            const float q = query[128 * h + channel];
            const float norm = sycl::reduce_over_group(group, q * q, sycl::plus<float>());
            const float dot = sycl::reduce_over_group(group, s * q, sycl::plus<float>());
            if (channel == 0) output[64 * h + row % 64] = dot * sycl::rsqrt(128.f * (norm + 1e-6f));
        }
        state[index] = s;
    });
}
}
