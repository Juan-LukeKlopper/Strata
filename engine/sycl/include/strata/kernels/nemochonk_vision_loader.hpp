#pragma once
#include <strata/artifact/gguf_reader.hpp>
#include <strata/kernels/nemochonk_vision.hpp>
#include <charconv>
#include <cctype>
#include <fstream>

namespace strata::nemochonk::vision {
inline Image read_ppm(const std::string& path, size_t patch, size_t longest) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot open " + path);
    auto field = [&]() {
        std::string token;
        while (stream >> std::ws && stream.peek() == '#')
            stream.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        while (stream && stream.peek() != EOF && !std::isspace(stream.peek()) && stream.peek() != '#') {
            if (token.size() >= 12) throw std::runtime_error("Oversized PPM field");
            token += char(stream.get());
        }
        if (token.empty()) throw std::runtime_error("Missing PPM field");
        return token;
    };
    auto dimension = [&]() {
        std::string s = field();
        int v = 0;
        auto result = std::from_chars(s.data(), s.data()+s.size(), v);
        if (result.ec != std::errc{} || result.ptr != s.data()+s.size() || v <= 0)
            throw std::runtime_error("Invalid PPM dimension");
        return v;
    };
    if (field() != "P6") throw std::runtime_error("Expected binary RGB PPM (P6)");
    const int width = dimension(), height = dimension();
    if (uint64_t(width)*height > 100000000 || field() != "255")
        throw std::runtime_error("PPM requires 8-bit samples and at most 100 megapixels");
    int separator = stream.get();
    if (!std::isspace(separator)) throw std::runtime_error("Missing PPM raster separator");
    if (separator == '\r' && stream.peek() == '\n') stream.get();
    std::vector<uint8_t> pixels(size_t(width)*height*3);
    if (!stream.read(reinterpret_cast<char*>(pixels.data()), pixels.size()))
        throw std::runtime_error("Truncated PPM raster");
    return preprocess(pixels.data(), height, width, patch, longest);
}

// Lifetime is one encoder invocation for common weights and one transformer
// block for streamed weights. No USM allocation survives an exception.
class VisionBuffers {
    sycl::queue& queue;
    const GgufFile& file;
    std::vector<float*> buffers;
public:
    VisionBuffers(sycl::queue& q, const GgufFile& g) : queue(q), file(g) {}
    VisionBuffers(const VisionBuffers&) = delete;
    VisionBuffers& operator=(const VisionBuffers&) = delete;
    void clear() {
        queue.wait();
        for (auto p : buffers) sycl::free(p, queue);
        buffers.clear();
    }
    ~VisionBuffers() { clear(); }
    float* allocate(size_t count) {
        buffers.push_back(nullptr);
        buffers.back() = sycl::malloc_device<float>(count, queue);
        if (!buffers.back()) throw std::bad_alloc();
        return buffers.back();
    }
    float* tensor(const std::string& name, std::vector<uint64_t> shape) {
        const auto t = file.find(name);
        if (!t || t->shape != shape || t->type > 1)
            throw std::runtime_error("Expected Pixtral F16/F32 tensor with matching shape: " + name);
        const size_t n = t->elements(), bytes = n * (t->type == 1 ? 2 : 4);
        const uint64_t available = file.file_size()-file.data_start();
        if (t->offset > available || bytes > available-t->offset)
            throw std::runtime_error("Truncated Pixtral tensor: " + name);
        float* dest = allocate(n);
        if (t->type == 0) {
            queue.memcpy(dest, file.tensor_data(*t), bytes);
        } else {
            auto release = [&](sycl::half* p) { queue.wait(); sycl::free(p, queue); };
            std::unique_ptr<sycl::half, decltype(release)> tmp(sycl::malloc_device<sycl::half>(n, queue), release);
            if (!tmp) throw std::bad_alloc();
            auto src = tmp.get();
            queue.memcpy(src, file.tensor_data(*t), bytes);
            queue.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
                dest[i] = static_cast<float>(src[i]);
            }).wait_and_throw();
        }
        return dest;
    }
};

// Return image embeddings [tokens,3072], including learned row breaks when present.
inline std::vector<float> encode_ppm(sycl::queue& q, const std::string& gguf_path,
                                     const std::string& ppm_path) {
    if (!q.is_in_order()) throw std::invalid_argument("Pixtral requires an in-order queue");
    GgufFile file(gguf_path);
    const auto arch = file.get("general.architecture");
    const auto projector = file.get("clip.projector_type");
    if (!arch || arch->s != "clip" || (projector && projector->s != "pixtral"))
        throw std::runtime_error("Expected Pixtral mmproj GGUF");
    auto dim = [&](const char* key, size_t fallback, size_t maximum) {
        auto v = file.get(std::string("clip.vision.") + key);
        if (!v) return fallback;
        if (!v->u || v->u > maximum) throw std::runtime_error(std::string("Invalid Pixtral ") + key);
        return size_t(v->u);
    };
    Config cfg;
    const size_t p = cfg.patch = dim("patch_size", 14, 64);
    const size_t d = cfg.dim = dim("embedding_length", 2048, 4096);
    const size_t f = cfg.ffn = dim("feed_forward_length", 6144, 16384);
    const size_t z = cfg.projection;
    cfg.layers = dim("block_count", 30, 128);
    cfg.heads = dim("attention.head_count", 16, d);
    if (dim("projection_dim", z, z) != z || dim("spatial_merge_size", 2, 2) != 2)
        throw std::runtime_error("Expected 3072-wide Pixtral projection with 2x2 merging");
    if (auto v = file.get("clip.vision.attention.layer_norm_epsilon")) cfg.eps = float(v->num());
    if (auto v = file.get("clip.rope.freq_base")) cfg.theta = float(v->num());
    if (!(cfg.eps > 0 && cfg.theta > 0 && std::isfinite(cfg.eps) && std::isfinite(cfg.theta)))
        throw std::runtime_error("Invalid Pixtral normalization or rotary base");
    const auto longest = dim("preproc_image_size", dim("image_size", 1540, 4096), 4096);
    auto image = read_ppm(ppm_path, p, longest);
    const size_t rows = image.height/(2*p), cols = image.width/(2*p);
    VisionBuffers common(q,file), block(q,file);
    Weights weights{
        common.tensor("v.patch_embd.weight", {p,p,3,d}),
        common.tensor("v.pre_ln.weight", {d}),
        common.tensor("mm.input_norm.weight", {d}),
        common.tensor("mm.patch_merger.weight", {4*d,d}),
        common.tensor("mm.1.weight", {d,z}),
        common.tensor("mm.2.weight", {z,z}),
    };
    if (file.find("v.token_embd.img_break"))
        weights.line_break = common.tensor("v.token_embd.img_break", {z});
    auto load = [&](size_t layer) {
        block.clear();
        std::string prefix = "v.blk." + std::to_string(layer) + ".";
        return Block{
            block.tensor(prefix+"ln1.weight", {d}),
            block.tensor(prefix+"attn_q.weight", {d,d}),
            block.tensor(prefix+"attn_k.weight", {d,d}),
            block.tensor(prefix+"attn_v.weight", {d,d}),
            block.tensor(prefix+"attn_out.weight", {d,d}),
            block.tensor(prefix+"ln2.weight", {d}),
            block.tensor(prefix+"ffn_gate.weight", {d,f}),
            block.tensor(prefix+"ffn_up.weight", {d,f}),
            block.tensor(prefix+"ffn_down.weight", {f,d}),
        };
    };
    auto rgb = common.allocate(image.chw.size());
    q.memcpy(rgb, image.chw.data(), image.chw.size()*sizeof(float));
    auto out = common.allocate((rows*cols + (weights.line_break ? rows-1 : 0))*z);
    size_t count = encode(q, cfg, weights, load, rgb, image.height, image.width, out);
    std::vector<float> embeddings(count*z);
    q.memcpy(embeddings.data(), out, embeddings.size()*sizeof(float)).wait_and_throw();
    return embeddings;
}
}
