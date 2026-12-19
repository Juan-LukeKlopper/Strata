#pragma once

#include <strata/artifact/gguf_reader.hpp>
#include <strata/kernels/nemochonk_moe.hpp>
#include <ggml-quants.h>
#include <array>
#include <cmath>
#include <vector>

namespace strata::nemochonk {

namespace cpu_detail {
// Match the activation block format used by the GGML CPU dot products.
// Round once per input vector, never once per output row.
inline void round_input(uint32_t type, const float* src, float* dst, size_t width) {
    if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_MXFP4) {
        std::vector<block_q8_0> blocks(width / 32);
        quantize_row_q8_0_ref(src, blocks.data(), width);
        dequantize_row_q8_0(blocks.data(), dst, width);
    } else {
        std::vector<block_q8_K> blocks(width / 256);
        quantize_row_q8_K_ref(src, blocks.data(), width);
        dequantize_row_q8_K(blocks.data(), dst, width);
    }
}

struct ExpertRows {
    const uint8_t* data;
    size_t stride;
    uint32_t type;

    float dot(size_t row, const float* x, size_t n) const {
        const auto p = data + row * stride;
        alignas(64) float tmp[4096];
        switch (type) {
            case GGML_TYPE_IQ2_S:
                dequantize_row_iq2_s(reinterpret_cast<const block_iq2_s*>(p), tmp, n);
                break;
            case GGML_TYPE_IQ3_S:
                dequantize_row_iq3_s(reinterpret_cast<const block_iq3_s*>(p), tmp, n);
                break;
            default:
                dequantize_row_mxfp4(reinterpret_cast<const block_mxfp4*>(p), tmp, n);
        }
        float sum = 0;
#ifdef _OPENMP
#pragma omp simd reduction(+:sum)
#endif
        for (size_t i = 0; i < n; ++i) sum += tmp[i] * x[i];
        return sum;
    }
};

inline ExpertRows checked_rows(const GgufFile& model, const std::string& name, size_t in, size_t out) {
    const auto t = model.find(name);
    if (!t || t->shape.size() < 3 || t->shape[0] != in || t->shape[1] != out ||
        t->shape[2] != 512 || (t->shape.size() == 4 && t->shape[3] != 1))
        throw std::runtime_error("missing or invalid NemoChonk expert tensor: " + name);
    size_t stride;
    switch (t->type) {
        case GGML_TYPE_IQ2_S: stride = in / 256 * sizeof(block_iq2_s); break;
        case GGML_TYPE_IQ3_S: stride = in / 256 * sizeof(block_iq3_s); break;
        case GGML_TYPE_MXFP4: stride = in / 32 * sizeof(block_mxfp4); break;
        default: throw std::runtime_error("unsupported expert type for " + name);
    }
    const auto size = model.file_size() - model.data_start();
    if (t->offset > size || stride * out * 512 > size - t->offset ||
        (t->type != GGML_TYPE_MXFP4 && (model.data_start() + t->offset) % 2))
        throw std::runtime_error("invalid expert data range: " + name);
    return {model.tensor_data(*t), stride, t->type};
}
} // namespace cpu_detail

// Read only the selected rows from the mmap. Each worker owns its contribution;
// summing in router order keeps results independent of the worker count.
inline std::vector<float> cpu_experts(const GgufFile& model, const std::string& prefix,
                                      const std::vector<float>& latent, const Routes& routes) {
    if (latent.size() != 768) throw std::invalid_argument("expected 768 latent values");
    const auto up = cpu_detail::checked_rows(model, prefix + "ffn_up_exps.weight", 768, 4096);
    const auto down = cpu_detail::checked_rows(model, prefix + "ffn_down_exps.weight", 4096, 768);
    for (int k = 0; k < 10; ++k)
        if (routes.id[k] < 0 || routes.id[k] >= 512 || !std::isfinite(routes.weight[k]))
            throw std::invalid_argument("invalid NemoChonk expert route");
    std::array<float, 768> input;
    cpu_detail::round_input(up.type, latent.data(), input.data(), input.size());
    std::array<std::array<float, 768>, 10> partial;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int k = 0; k < 10; ++k) {
        const size_t e = routes.id[k];
        float hidden[4096];
        for (int i = 0; i < 4096; ++i) {
            const float v = up.dot(e * 4096 + i, input.data(), 768);
            const float a = v > 0 ? 16.f * std::tanh(v / 16.f) : 0.f;
            hidden[i] = a * a;
        }
        cpu_detail::round_input(down.type, hidden, hidden, 4096);
        for (int i = 0; i < 768; ++i)
            partial[k][i] = routes.weight[k] * down.dot(e * 768 + i, hidden, 4096);
    }
    std::vector<float> result(768);
    for (const auto& part : partial)
        for (int i = 0; i < 768; ++i) result[i] += part[i];
    return result;
}
}
