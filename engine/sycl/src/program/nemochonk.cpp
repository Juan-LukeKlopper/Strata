#include <strata/kernels/nemochonk_vision_loader.hpp>
// Intel SYCL single-sequence NemoChonk Nano GGUF runner.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <poll.h>
#include <iostream>
#include <numeric>
#include <sstream>
#include <strata/artifact/gguf_reader.hpp>
#include <strata/kernels/nemochonk_cpu.hpp>
#include <strata/kernels/nemochonk_dsa.hpp>
#include <strata/kernels/nemochonk_gdp.hpp>
#include <strata/kernels/nemochonk_mix.hpp>
#include <strata/kernels/nemochonk_moe.hpp>

namespace strata::nemochonk {
using Vec = std::vector<float>;
using std::string;

static void check(bool valid, const string &reason) {
    if (!valid)
        throw std::runtime_error(reason);
}
static Vec add(Vec a, const Vec &b) {
    check(a.size() == b.size(), "residual width mismatch");
    for (size_t i = 0; i < a.size(); ++i)
        a[i] += b[i];
    return a;
}
static Vec norm(Vec x, const Vec &weight, const Vec &bias = {}) {
    const bool center = !bias.empty();
    check(weight.size() == x.size() && (!center || bias.size() == x.size()), "norm width");
    const float mean = center ? std::accumulate(x.begin(), x.end(), 0.) / x.size() : 0;
    double sum = 0;
    for (float &v : x) {
        v -= mean;
        sum += v * v;
    }
    float scale = 1 / std::sqrt(sum / x.size() + (center ? 1e-6 : 1e-5));
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = x[i] * scale * weight[i] + (center ? bias[i] : 0);
    return x;
}

struct Model {
    GgufFile file;
    sycl::queue queue{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::map<string, const TensorInfo *> tensors;
    std::map<string, uint8_t *> gpu;
    std::map<string, Vec> weights;
    string block;
    struct Cache {
        Vec history, state;
        std::vector<sycl::half> k, v, index;
    } cache[41];
    template <class T> T *alloc(size_t n) {
        auto p = sycl::malloc_shared<T>(n, queue);
        if (!p)
            throw std::bad_alloc();
        return p;
    }
    // Reuse staging storage between synchronous projections and attention.
    float *work = nullptr;
    const size_t capacity;
    explicit Model(const string &path, size_t context) : file(path), capacity(context) {
        check(file.get("general.architecture") && file.get("general.architecture")->s == "nemochonk",
              "expected NemoChonk GGUF");
        for (const auto &[name, expected] : std::map<string, int>{{"block_count", 41},
                                                                  {"embedding_length", 3072},
                                                                  {"expert_count", 512},
                                                                  {"expert_used_count", 10},
                                                                  {"moe_latent_size", 768},
                                                                  {"hyper_connection.count", 3},
                                                                  {"attention.indexer.top_k", 2048},
                                                                  {"attention.head_count", 16}}) {
            auto value = file.get("nemochonk." + name);
            check(value && value->num() == expected, "unsupported Nano metadata: " + name);
        }
        auto space = file.get("nemochonk.router_bias_space");
        check(space && space->s == "score", "expected score-space router bias");
        check(context <= 1048576, "context exceeds 1M");
        for (const auto &t : file.tensors()) {
            int unit, bytes;
            check(block_geometry(t.type, unit, bytes) && !t.shape.empty() && t.shape[0] % unit == 0,
                  "unsupported tensor " + t.name);
            uint64_t n = 1;
            for (auto d : t.shape) {
                check(d && n <= UINT64_MAX / d, "bad shape " + t.name);
                n *= d;
            }
            auto available = file.file_size() - file.data_start();
            check(t.offset <= available && n / unit <= (available - t.offset) / bytes, "truncated " + t.name);
            check(t.offset % 2 == 0 && (t.type != 0 || t.offset % 4 == 0), "unaligned " + t.name);
            check(tensors.emplace(t.name, &t).second, "duplicate " + t.name);
        }
        work = alloc<float>(400000 + context * 321);
        std::cerr << queue.get_device().get_info<sycl::info::device::name>() << '\n';
    }
    ~Model() {
        for (auto &pair : gpu)
            sycl::free(pair.second, queue);
        sycl::free(work, queue);
    }
    const TensorInfo &tensor(const string &name) {
        auto it = tensors.find(block + name);
        check(it != tensors.end(), "missing " + block + name);
        return *it->second;
    }
    const Vec &w(string name, size_t size) {
        if (name.find(".bias") == string::npos)
            name += ".weight";
        auto &t = tensor(name);
        check(t.elements() == size && t.type <= 1, "invalid " + t.name);
        auto &v = weights[t.name];
        if (v.empty()) {
            auto p = file.tensor_data(t);
            v.resize(size);
            if (!t.type)
                std::memcpy(v.data(), p, size * 4);
            else
                std::copy_n(reinterpret_cast<const sycl::half *>(p), size, v.begin());
        }
        return v;
    }
    Vec embedding(int id) {
        block.clear();
        auto &t = tensor("token_embd.weight");
        check(id >= 0 && id < 262144 && t.shape[0] == 3072 && t.elements() == 3072 * 262144 && t.type == 8,
              "token embedding");
        auto p = file.tensor_data(t) + size_t(id) * 96 * 34;
        Vec v(3072);
        for (int i = 0; i < 3072; ++i) {
            auto b = p + i / 32 * 34;
            v[i] = float(*reinterpret_cast<const sycl::half *>(b)) * int8_t(b[2 + i % 32]);
        }
        return v;
    }
    Vec mm(const string &name, const Vec &x, size_t rows) {
        auto &t = tensor(name + ".weight");
        const size_t cols = x.size();
        check(cols == t.shape[0] && rows * cols == t.elements() && (t.type == 8 || t.type == 0),
              "matrix " + t.name);
        const bool quant = t.type == 8;
        const size_t bytes = quant ? rows * cols / 32 * 34 : rows * cols * 4;
        auto &ptr = gpu[t.name];
        if (!ptr) {
            ptr = sycl::malloc_device<uint8_t>(bytes, queue);
            if (!ptr)
                throw std::bad_alloc();
            queue.memcpy(ptr, file.tensor_data(t), bytes).wait_and_throw();
        }
        auto matrix = ptr;
        auto input = work, output = work + cols;
        if (quant)
            cpu_detail::round_input(t.type, x.data(), input, cols);
        else
            std::copy(x.begin(), x.end(), input);
        queue
            .parallel_for(sycl::nd_range<1>(rows * 32, 32),
                          [=](sycl::nd_item<1> item) {
                              size_t row = item.get_group_linear_id(), lane = item.get_local_linear_id();
                              float sum = 0;
                              for (size_t i = lane; i < cols; i += 32) {
                                  auto j = row * cols + i;
                                  float a;
                                  if (quant) {
                                      auto b = matrix + j / 32 * 34;
                                      a = float(*reinterpret_cast<const sycl::half *>(b)) * int8_t(b[2 + lane]);
                                  } else
                                      a = reinterpret_cast<const float *>(matrix)[j];
                                  sum += a * input[i];
                              }
                              float dot = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
                              if (!lane)
                                  output[row] = dot;
                          })
            .wait_and_throw();
        return Vec(output, output + rows);
    }
    Vec recurrent(const Vec &x, Cache &c) {
        auto q = mm("attn_q", x, 3072), k = mm("attn_k", x, 9216), v = mm("attn_v", x, 4608);
        auto a = mm("ssm_alpha", x, 24), b = mm("ssm_beta", x, 72), gate = mm("attn_gate", x, 1536);
        constexpr size_t width = 16896, states = 24 * 64 * 128;
        auto input = work, conv = input + width, history = conv + 4 * width, mixed = history + 3 * width;
        auto state = mixed + width, beta = state + states, decay = beta + 72, out = decay + 24;
        auto z = out + 1536, gain = z + 1536, result = gain + 1536;
        c.history.resize(3 * width);
        c.state.resize(states);
        std::copy(q.begin(), q.end(), input);
        std::copy(k.begin(), k.end(), input + 3072);
        std::copy(v.begin(), v.end(), input + 12288);
        std::copy_n(w("ssm_conv1d", 4 * width).data(), 4 * width, conv);
        std::copy(c.history.begin(), c.history.end(), history);
        std::copy(c.state.begin(), c.state.end(), state);
        std::copy(gate.begin(), gate.end(), z);
        std::copy_n(w("ssm_norm", 1536).data(), 1536, gain);
        auto &dt = w("ssm_dt.bias", 24);
        auto &rate = w("ssm_a", 24);
        for (int h = 0; h < 24; h++) {
            float raw = a[h] + dt[h];
            decay[h] = std::exp(rate[h] * (std::max(raw, 0.f) + std::log1p(std::exp(-std::abs(raw)))));
        }
        gdp_conv(queue, 1, width, input, conv, history, mixed).wait_and_throw();
        // GGUF packs update before head. The recurrent kernel groups by head.
        for (int h = 0; h < 24; h++)
            for (int u = 0; u < 3; u++) {
                int src = u * 24 + h, dst = h * 3 + u;
                beta[dst] = b[src];
                std::copy_n(mixed + 3072 + 128 * src, 128, input + 3072 + 128 * dst);
                std::copy_n(mixed + 12288 + 64 * src, 64, input + 12288 + 64 * dst);
            }
        gdp(queue, 1, 24, mixed, input + 3072, input + 12288, beta, decay, state, out);
        gdp_gate(queue, 1, 24, out, z, gain, result).wait_and_throw();
        std::copy_n(history, 3 * width, c.history.begin());
        std::copy_n(state, states, c.state.begin());
        return mm("attn_output", Vec(result, result + 1536), 3072);
    }
    Vec attention(const Vec &x, Cache &c) {
        size_t past = c.k.size() / 256;
        check(past < capacity, "context exhausted");
        auto query = mm("attn_q", x, 4096), key = mm("attn_k", x, 256), value = mm("attn_v", x, 256);
        auto index = norm(mm("indexer.attn_k", x, 128), w("indexer.k_norm", 128), w("indexer.k_norm.bias", 128));
        c.k.insert(c.k.end(), key.begin(), key.end());
        c.v.insert(c.v.end(), value.begin(), value.end());
        c.index.insert(c.index.end(), index.begin(), index.end());
        auto q = work, out = q + 4096, logits = out + 4096, iq = logits + 32768, iw = iq + 512;
        auto ids = reinterpret_cast<int *>(iw + 4);
        auto scores = iw + 2052;
        auto keys = reinterpret_cast<sycl::half *>(scores + capacity);
        auto values = keys + 256 * capacity, indices = values + 256 * capacity;
        if (past >= 2048) {
            auto query_index =
                mm("indexer.attn_q_b", norm(x, w("indexer.q_norm", 3072), w("indexer.q_norm.bias", 3072)), 512);
            auto weights_ = mm("indexer.proj", x, 4);
            std::copy(query_index.begin(), query_index.end(), iq);
            std::copy(weights_.begin(), weights_.end(), iw);
            std::copy(c.index.begin(), c.index.end(), indices);
        }
        std::copy(query.begin(), query.end(), q);
        std::copy(c.k.begin(), c.k.end(), keys);
        std::copy(c.v.begin(), c.v.end(), values);
        if (past >= 2048)
            dsa_index(queue, 1, past, iq, iw, indices, scores, ids);
        mqa(queue, 1, past, q, keys, values, past >= 2048 ? ids : nullptr, logits, out).wait_and_throw();
        return mm("attn_output", Vec(out, out + 4096), 3072);
    }
    Vec ffn(const Vec &x, const Vec &shortcut) {
        bool dense = shortcut.empty();
        string suffix = dense ? "" : "_shexp";
        auto hidden = mm("ffn_up" + suffix, x, dense ? 12288 : 4096);
        for (auto &f : hidden)
            f = squared_relu(f, 16);
        auto shared = mm("ffn_down" + suffix, hidden, 3072);
        if (dense)
            return shared;
        auto logits = mm("ffn_gate_inp", shortcut, 512);
        std::copy(logits.begin(), logits.end(), work);
        std::copy_n(w("exp_probs_b.bias", 512).data(), 512, work + 512);
        auto routes = reinterpret_cast<Routes *>(work + 1024);
        select_routes(queue, MoeShape{3072, 4096}, work, work + 512, routes).wait_and_throw();
        auto selected = *routes;
        auto latent = cpu_experts(file, block, mm("ffn_latent_down", shortcut, 768), selected);
        return add(shared, mm("ffn_latent_up", norm(latent, w("ffn_routed_norm", 768)), 3072));
    }
    Vec trunk(const Vec &embedding_) {
        Vec streams[3] = {embedding_, embedding_, embedding_};
        auto read = [&](string name, string gain) {
            auto &r = w("hc_" + name + "_read", 3);
            Vec x(3072);
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3072; j++)
                    x[j] += streams[i][j] * r[i];
            return norm(x, w(gain, 3072));
        };
        auto write = [&](string name, const Vec &update) {
            auto &mix = w("hc_" + name + "_mix", 9);
            auto &weight = w("hc_" + name + "_write", 3);
            for (int j = 0; j < 3072; j++) {
                float old[] = {streams[0][j], streams[1][j], streams[2][j]};
                for (int i = 0; i < 3; i++)
                    streams[i][j] =
                        weight[i] * update[j] + std::inner_product(old, old + 3, mix.begin() + 3 * i, 0.f);
            }
        };
        for (int i = 0; i < 40; ++i) {
            block = "blk." + std::to_string(i) + ".";
            auto x = read("attn", "attn_norm");
            Vec shortcut;
            if (tensors.count(block + "hc_moe_read.weight"))
                shortcut = read("moe", "ffn_pre_exp_norm");
            write("attn", tensors.count(block + "ssm_a.weight") ? recurrent(x, cache[i]) : attention(x, cache[i]));
            if (tensors.count(block + "ffn_norm.weight"))
                write("ffn", ffn(read("ffn", "ffn_norm"), shortcut));
        }
        block.clear();
        return read("head", "output_norm");
    }
    Vec draft(const Vec &hidden, int token) {
        auto e = embedding(token);
        block = "blk.40.";
        e = norm(e, w("nextn.enorm", 3072));
        auto h = norm(hidden, w("nextn.hnorm", 3072));
        e.insert(e.end(), h.begin(), h.end());
        auto x = mm("nextn.eh_proj", e, 3072);
        auto y = add(x, attention(norm(x, w("attn_norm", 3072)), cache[40]));
        auto z = ffn(norm(y, w("ffn_norm", 3072)), norm(x, w("ffn_pre_exp_norm", 3072)));
        return norm(add(y, z), w("nextn.shared_head_norm", 3072));
    }
    int pick(const Vec &h) {
        block.clear();
        auto logits = mm("output", h, 262144);
        for (float v : logits)
            check(std::isfinite(v), "non-finite logits");
        auto best = std::max_element(logits.begin(), logits.end());
        return best - logits.begin();
    }
};

static int number(const string &s) {
    int n = 0;
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, n);
    check(result.ec == std::errc{} && result.ptr == end && n >= 0, "invalid nonnegative integer");
    return n;
}

// Both the CLI and Strata's resident engine run the same decode loop.
static void generate(Model &m, const std::vector<int> &prompt, const Vec &image,
                     int limit, int depth, int budget, bool serve = false) {
    using Clock = std::chrono::steady_clock;
    const auto start_time = Clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double, std::milli>(Clock::now() - start_time).count(); };
    double prompt_ms = 0;
    int n = 0, accepted = 0, offered = 0;
    size_t read = 0;
    auto done = [&](const char *finish) {
        if (serve) {
            double ms = elapsed();
            if (!n) prompt_ms = ms;
            std::cout << "DONE " << n << ' ' << prompt.size() << ' ' << prompt_ms << ' '
                      << ms - prompt_ms << ' ' << finish << ' ' << accepted << ' ' << offered << " 0" << std::endl;
        } else {
            std::cout << std::endl;
        }
    };
    auto cancelled = [&]() {
        if (!serve) return false;
        pollfd fd{0, POLLIN, 0};
        if (poll(&fd, 1, 0) <= 0) return false;
        // Strata serializes GEN. Only STOP, QUIT or EOF may interrupt it.
        string command;
        if (!std::getline(std::cin, command) || command == "QUIT")
            std::cin.setstate(std::ios::eofbit);
        return true;
    };
    // Only immutable weights and scratch space survive across requests.
    for (auto &layer : m.cache) layer = Model::Cache{};
    Vec h;
    for (int token : prompt) {
        if (cancelled()) return done("cancel");
        if (depth && !h.empty())
            m.draft(h, token);
        if (token == 10 && !image.empty()) {
            for (size_t i = 0; i < image.size(); i += 3072)
                h = m.trunk(Vec(image.begin() + i, image.begin() + i + 3072));
        } else
            h = m.trunk(m.embedding(token));
        ++read;
        if (serve && (read % 8 == 0 || read == prompt.size()))
            std::cout << "PP " << read << ' ' << prompt.size() << ' ' << elapsed() << std::endl;
    }
    prompt_ms = elapsed();
    // The Nano tokenizer reserves 34 and 35 for [THINK] and [/THINK].
    // Inject the close token before drafting the next window. Both the
    // target and MTP layer then consume it through their normal paths.
    bool thinking = false;
    int next = m.pick(h);
    if (!serve) std::cout << "tokens: ";
    while (n < limit) {
        if (cancelled()) return done("cancel");
        std::vector<int> candidates;
        auto &cache = m.cache[40];
        size_t start = cache.k.size() / 256;
        Vec state = h;
        int current = next;
        for (int j = 0; j < depth && j + 1 < limit - n && current != 2; ++j) {
            state = m.draft(state, current);
            current = m.pick(state);
            candidates.push_back(current);
            ++offered;
        }
        // Verify greedily and discard speculative KV beyond the accepted prefix.
        // Only the first draft KV used the true target hidden state.
        // Replay accepted tokens with their verified states on the MTP layer.
        if (!candidates.empty()) {
            cache.k.resize((start + 1) * 256);
            cache.v.resize((start + 1) * 256);
            cache.index.resize((start + 1) * 128);
        }
        size_t used = 0;
        do {
            if (cancelled()) return done("cancel");
            if (used) ++accepted;
            int id = next;
            if (serve)
                std::cout << "T " << id << std::endl;
            else
                std::cout << (n ? "," : "") << id << std::flush;
            ++n;
            if (id == 34) thinking = true;
            if (id == 35) thinking = false;
            if (id == 2 || n == limit)
                return done(id == 2 ? "stop" : "length");
            if (depth && used)
                m.draft(h, id);
            h = m.trunk(m.embedding(id));
            if (thinking && budget > 0 && --budget == 0)
                next = 35;
            else
                next = m.pick(h);
            ++used;
        } while (used <= candidates.size() && candidates[used - 1] == next);
    }
    return;
}

static int serve_model(const string &path, int context, int depth) {
    check(context > 0 && context <= 1048576 && depth <= 3, "invalid context or depth");
    Model model(path, context);
    std::cout << "INFO engine=nemochonk_intel arch=nemochonk images=0\nREADY " << context << " stop" << std::endl;
    string line;
    while (std::getline(std::cin, line) && line != "QUIT") {
        if (line == "STOP") continue;  // STOP can race the last token.
        std::vector<int> prompt;
        int limit = 0, budget = 0;
        try {
            std::istringstream input(line);
            string cmd, count, ids, extra;
            input >> cmd >> count >> ids;
            check(cmd == "GEN", "expected GEN");
            limit = number(count);
            if (ids.rfind("reasoning_budget=", 0) == 0) {
                budget = number(ids.substr(17));
                ids.clear();
                input >> ids;
            }
            check(limit > 0 && limit < context && budget <= limit, "invalid generation limits");
            check(!ids.empty() && ids.back() != ',' && !(input >> extra), "expected prompt IDs");
            std::istringstream tokens(ids);
            string token;
            while (std::getline(tokens, token, ',')) {
                int id = number(token);
                check(id < 262144, "invalid prompt token");
                check(prompt.size() < size_t(context - limit), "prompt exceeds context");
                prompt.push_back(id);
            }
        } catch (const std::runtime_error &e) {
            std::cout << "ERR " << e.what() << std::endl;
            continue;
        }
        generate(model, prompt, {}, limit, depth, budget, true);
    }
    return 0;
}
} // namespace strata::nemochonk

int main(int argc, char **argv) try {
    using namespace strata::nemochonk;
    if (argc == 5 && string(argv[1]) == "--serve")
        return serve_model(argv[2], number(argv[3]), number(argv[4]));
    check(argc == 5 || argc == 7, "usage: nemochonk_intel MODEL IDS MAX_NEW DEPTH [--reasoning-budget N | MMPROJ PPM]");
    int limit = std::stoi(argv[3]), depth = std::stoi(argv[4]);
    check(limit > 0 && limit <= 1048576 && depth >= 0 && depth <= 3, "invalid generation limits");
    std::istringstream args(argv[2]);
    std::istream &input = string(argv[2]) == "-" ? std::cin : args;
    string item;
    std::vector<int> prompt;
    while (std::getline(input, item, ','))
        prompt.push_back(std::stoi(item));
    check(!prompt.empty(), "empty prompt");
    Vec image;
    int budget = 0;
    if (argc == 7 && string(argv[5]) == "--reasoning-budget") {
        budget = std::stoi(argv[6]);
        check(budget >= 0 && budget <= limit, "invalid reasoning budget");
    } else if (argc == 7) {
        check(depth == 0, "vision requires depth 0");
        check(std::count(prompt.begin(), prompt.end(), 10) == 1, "expected one image marker");
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
        image = vision::encode_ppm(q, argv[5], argv[6]);
        check(!image.empty() && image.size() % 3072 == 0, "invalid image features");
    }
    Model m(argv[1], prompt.size() + image.size() / 3072 + limit + depth);
    generate(m, prompt, image, limit, depth, budget);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
