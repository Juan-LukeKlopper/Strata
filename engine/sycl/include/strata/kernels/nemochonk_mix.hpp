#pragma once
#include <sycl/sycl.hpp>

namespace strata::nemochonk {
// FP32 USM tensors. Use an in-order queue or wait for the returned event.
// Each token has three contiguous residual streams [tokens,3,width].
inline sycl::event wide_init(sycl::queue& queue, size_t tokens, size_t width,
                             const float* embedding, float* streams) {
    return queue.parallel_for(sycl::range<1>(tokens * width), [=](sycl::id<1> id) {
        const size_t i = id[0];
        for (size_t r = 0; r < 3; ++r)
            streams[(3 * (i / width) + r) * width + i % width] = embedding[i];
    });
}

// Read weights are sigmoid logits, not a softmax. Save the shortcut before
// updating streams so the routed experts see the pre-mixer residual.
inline sycl::event wide_read(sycl::queue& queue, size_t tokens, size_t width,
                             const float* streams, const float* read_logits,
                             const float* norm, float* out, float eps = 1e-5f) {
    return queue.parallel_for(sycl::nd_range<1>(tokens * 128, 128), [=](sycl::nd_item<1> item) {
        const size_t t = item.get_group_linear_id(), lane = item.get_local_linear_id();
        const auto input = streams + t * width * 3;
        auto row = out + t * width;
        float scale[3];
        for (size_t r = 0; r < 3; ++r) scale[r] = 1.f / (1.f + sycl::exp(-read_logits[r]));
        float sum = 0;
        for (size_t j = lane; j < width; j += 128) {
            float mix = 0;
            for (size_t r = 0; r < 3; ++r) mix = sycl::fma(input[r * width + j], scale[r], mix);
            row[j] = mix;
            sum += mix * mix;
        }
        sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
        const float inv = sycl::rsqrt(sum / float(width) + eps);
        for (size_t j = lane; j < width; j += 128) row[j] *= norm[j] * inv;
    });
}

inline sycl::event wide_write(sycl::queue& queue, size_t tokens, size_t width,
                              float* streams, const float* write_logits, const float* retention_logits,
                              const float* update, const float* extra = nullptr, float max_forget = .1f) {
    return queue.parallel_for(sycl::range<1>(tokens * width), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const float u = update[i] + (extra ? extra[i] : 0.f);
        for (size_t r = 0; r < 3; ++r) {
            const float retain = 1.f - max_forget / (1.f + sycl::exp(retention_logits[r]));
            const float gain = 2.f / (1.f + sycl::exp(-write_logits[r]));
            auto& s = streams[(3 * (i / width) + r) * width + i % width];
            s = sycl::fma(s, retain, gain * u);
        }
    });
}

// Depthwise causal conv followed by SiLU. Weights [channels,4], history
// [channels,3] oldest first. Zero history at the start of each sequence.
inline sycl::event gdp_conv(sycl::queue& queue, size_t tokens, size_t channels,
                            const float* input, const float* weight, float* state, float* out) {
    return queue.parallel_for(sycl::range<1>(channels), [=](sycl::id<1> id) {
        const size_t c = id[0];
        auto s = state + 3 * c;
        auto w = weight + 4 * c;
        float a = s[0], b = s[1], d = s[2];
        for (size_t t = 0; t < tokens; ++t) {
            const size_t i = t * channels + c;
            const float x = input[i];
            const float y = a * w[0] + b * w[1] + d * w[2] + x * w[3];
            out[i] = y / (1.f + sycl::exp(-y));
            a = b;
            b = d;
            d = x;
        }
        s[0] = a;
        s[1] = b;
        s[2] = d;
    });
}

// Produce the once-per-token multiplier for gdp().
inline sycl::event gdp_decay(sycl::queue& queue, size_t tokens, size_t heads,
                             const float* raw, const float* log_a, const float* bias,
                             float* out, float lower_bound = -1e30f) {
    return queue.parallel_for(sycl::range<1>(tokens * heads), [=](sycl::id<1> id) {
        const size_t i = id[0], h = i % heads;
        const float x = raw[i] + bias[h];
        const float dt = sycl::fmax(x, 0.f) + sycl::log1p(sycl::exp(-sycl::fabs(x)));
        out[i] = sycl::exp(sycl::fmax(-sycl::exp(log_a[h]) * dt, lower_bound));
    });
}

// Apply SiLU gate before the per-head RMSNorm. Scale [heads,64].
inline sycl::event gdp_gate(sycl::queue& queue, size_t tokens, size_t heads,
                            const float* input, const float* gate, const float* weight,
                            float* out, float eps = 1e-5f) {
    return queue.parallel_for(sycl::nd_range<1>(tokens * heads * 64, 64), [=](sycl::nd_item<1> item) {
        const size_t i = item.get_global_linear_id();
        const float g = input[i] * gate[i] / (1.f + sycl::exp(-gate[i]));
        const float sum = sycl::reduce_over_group(item.get_group(), g * g, sycl::plus<float>());
        out[i] = g * sycl::rsqrt(sum / 64.f + eps) * weight[i % (heads * 64)];
    });
}
}
