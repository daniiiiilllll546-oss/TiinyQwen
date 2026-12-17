#include "tiinyqwen/core/model_config.hpp"
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>

namespace tiinyqwen {
Result<ModelConfig> ModelConfig::for_type(std::string_view t) {
    ModelConfig c;
    c.type = t;
    if (t == "qwen3_5") {
        c.layers = c.dnpu_layers = 64;
        c.hidden_size = 5120;
        c.streams = 1;
        c.intermediate = 17408;
        c.gate = Gate::Swish;
        c.ring.num_gdn_layers = 48;
        c.ring.num_value_heads = 48;
        c.ring.conv_channels = 10240;
        c.ring.has_ple_conv = false;
    } else if (t == "qwen4_moe" || t == "qwen4_exp") {
        bool flash = t == "qwen4_exp";
        c.layers = flash ? 48 : 40;
        c.dnpu_layers = flash ? 35 : 40;
        c.hidden_size = flash ? 2560 : 2048;
        c.streams = 4;
        c.hc_rank = c.hidden_size / 8;
        c.experts = flash ? 512 : 256;
        c.top_k = flash ? 10 : 8;
        c.intermediate = c.hidden_size / 4;
        c.gate = Gate::Sigmoid;
        c.ple.emplace();
        c.qsa.emplace();
        if (flash) {
            c.ring.num_gdn_layers = 27;
            c.ring.num_value_heads = 48;
            c.ring.ple_width = c.ring.conv_channels = 10240;
            c.ring.gdn_state_dtype = DType::BF16;
            c.ple->ngram_vocab_size_base = 20000000;
            c.ple->pad_multiple = 128;
            c.ple->head_dim = 160;
            c.qsa->num_qsa_layers = 12;
            c.qsa->dnpu_qsa_layers = 8;
        }
    } else
        return Error{ErrCode::ModelMismatch, 0, "Unsupported model_type"};
    return c;
}
Result<ModelConfig> ModelConfig::load(std::string_view path) try {
    std::ifstream in{std::string(path)};
    if (!in)
        return Error{ErrCode::IoError, errno, "Cannot open target config"};
    const auto doc = nlohmann::json::parse(in);
    auto model = for_type(doc.at("model_type").get<std::string>());
    if (!model.ok())
        return model;
    const auto &c = model.value();
    const auto &t = doc.at("text_config");
    const auto &layers = t.at("layer_types");
    if (t.at("hidden_size") != c.hidden_size || t.at("num_hidden_layers") != c.layers ||
        layers.size() != c.layers || t.at("vocab_size") != 248320 ||
        t.at("linear_num_value_heads") != c.ring.num_value_heads ||
        t.at("output_gate_type") != (c.gate == Gate::Swish ? "swish" : "sigmoid") ||
        t.at(c.experts ? "moe_intermediate_size" : "intermediate_size") != c.intermediate ||
        (c.ple && (t.at("hc_count") != c.streams || t.at("hc_lowrank") != c.hc_rank ||
                   t.at("num_experts") != c.experts || t.at("num_experts_per_tok") != c.top_k ||
                   t.at("ngram_vocab_size_base") != c.ple->ngram_vocab_size_base ||
                   t.at("ple_embed_dim") != 16 * c.ple->head_dim)))
        return Error{ErrCode::ModelMismatch, 0, "Unsupported checkpoint dimensions or gate"};
    for (unsigned i = 0; i < c.layers; i++)
        if (layers.at(i) != (c.full_attention(i) ? "full_attention" : "linear_attention"))
            return Error{ErrCode::ModelMismatch, 0, "Expected repeated GDN/GDN/GDN/attention"};
    return model;
} catch (const nlohmann::json::exception &e) {
    return Error{ErrCode::ModelMismatch, 0, e.what()};
}

namespace {
using Input = std::span<const float>;
using Output = std::span<float>;
Result<void> normalize(Input x, Input w, Output y, float eps, float offset) {
    if (x.empty() || x.size() != y.size() || w.size() != x.size() || !(eps > 0))
        return Error{ErrCode::InvalidArg, 0, "Invalid RMSNorm dimensions or epsilon"};
    float sum = 0;
    for (float a : x)
        sum += a * a;
    float inv = 1 / std::sqrt(sum / x.size() + eps);
    for (size_t i = 0; i < x.size(); ++i)
        y[i] = x[i] * inv * (offset + w[i]);
    return {};
}
} // namespace
Result<void> rmsnorm(Input x, Input w, Output y, float eps) { return normalize(x, w, y, eps, 0); }
Result<void> offset_rmsnorm(Input x, Input w, Output y, float eps) { return normalize(x, w, y, eps, 1); }
Result<void> grouped_offset_rmsnorm(Input x, Input w, Output y, float eps) {
    size_t h = x.size() / 4;
    if (x.size() != 4 * h || y.size() != x.size() || (w.size() != h && w.size() != 4 * h))
        return Error{ErrCode::InvalidArg, 0, "Expected four streams"};
    for (unsigned s = 0; s < 4; s++) {
        auto r = offset_rmsnorm(x.subspan(s * h, h), w.size() == h ? w : w.subspan(s * h, h),
                                y.subspan(s * h, h), eps);
        if (!r.ok())
            return r;
    }
    return {};
}
Result<void> gated_norm(Input x, Input z, Input w, Gate gate, Output y, float eps) {
    if (z.size() != x.size())
        return Error{ErrCode::InvalidArg, 0, "Gate shape mismatch"};
    auto r = rmsnorm(x, w, y, eps);
    if (!r.ok())
        return r;
    for (size_t i = 0; i < x.size(); ++i)
        y[i] *= (gate == Gate::Swish ? z[i] : 1.f) / (1.f + std::exp(-z[i]));
    return {};
}
} // namespace tiinyqwen

#define PCRE2_CODE_UNIT_WIDTH 8
#include <algorithm>
#include <openssl/evp.h>
#include <pcre2.h>
#include <queue>
#include <unordered_map>

namespace tiinyqwen {
struct QwenTokenizer::Vocabulary {
    std::unordered_map<std::string_view, int32_t> ranks;
    std::vector<std::string> bytes = std::vector<std::string>(248044);
    std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> split{nullptr, pcre2_code_free};

    void merge(std::string_view piece, std::vector<int32_t> &out) const {
        if (auto token = ranks.find(piece); token != ranks.end()) {
            out.push_back(token->second);
            return;
        }
        // Adjacent merges invalidate only the two neighboring pairs. Use the
        // byte offset to break equal-rank ties from left to right.
        struct Node {
            size_t prev, next;
        };
        struct Pair {
            int32_t rank;
            size_t left, right, end;
            auto operator<=>(const Pair &) const = default;
        };
        std::vector<Node> nodes(piece.size() + 1);
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> queue;
        for (size_t i = 0; i < nodes.size(); i++)
            nodes[i] = {i - 1, i + 1};
        auto offer = [&](size_t left) {
            if (left >= piece.size())
                return;
            size_t right = nodes[left].next;
            if (right >= piece.size())
                return;
            size_t end = nodes[right].next;
            auto it = ranks.find(piece.substr(left, end - left));
            if (it != ranks.end())
                queue.push({it->second, left, right, end});
        };
        for (size_t i = 0; i < piece.size(); i++)
            offer(i);
        while (!queue.empty()) {
            auto [rank, l, r, e] = queue.top();
            queue.pop();
            if (nodes[l].next != r || nodes[r].next != e)
                continue;
            nodes[r].next = SIZE_MAX;
            nodes[l].next = e;
            nodes[e].prev = l;
            offer(nodes[l].prev);
            offer(l);
        }
        for (size_t i = 0; i < piece.size(); i = nodes[i].next)
            out.push_back(ranks.at(piece.substr(i, nodes[i].next - i)));
    }
};

Result<QwenTokenizer> QwenTokenizer::load(std::string_view path) try {
    std::ifstream in{std::string(path)};
    if (!in)
        return Error{ErrCode::IoError, errno, "Cannot open tiktoken.model"};
    QwenTokenizer t;
    t.vocab_ = std::make_shared<Vocabulary>();
    auto &v = *t.vocab_;
    v.ranks.reserve(v.bytes.size());
    std::string b64;
    size_t rank;
    const Error bad{ErrCode::ModelMismatch, 0, "Malformed Qwen tiktoken ranks"};
    while (in >> b64) {
        if (!(in >> rank) || rank >= v.bytes.size() || b64.empty() || b64.size() % 4 || b64.size() > 4096 ||
            !v.bytes[rank].empty())
            return bad;
        auto &dst = v.bytes[rank];
        dst.resize(b64.size());
        int n = EVP_DecodeBlock(reinterpret_cast<unsigned char *>(dst.data()),
                                reinterpret_cast<const unsigned char *>(b64.data()), b64.size());
        if (b64.back() == '=')
            --n;
        if (b64[b64.size() - 2] == '=')
            --n;
        if (n <= 0)
            return bad;
        dst.resize(n);
        if (!v.ranks.emplace(dst, rank).second)
            return bad;
    }
    if (v.ranks.size() != v.bytes.size())
        return bad;
    for (unsigned i = 0; i < 256; i++) {
        char byte = char(i);
        if (!v.ranks.contains({&byte, 1}))
            return bad;
    }
    constexpr char pattern[] =
        R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
    int err;
    PCRE2_SIZE offset;
    v.split.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern), PCRE2_ZERO_TERMINATED,
                                PCRE2_UTF | PCRE2_UCP, &err, &offset, nullptr));
    if (!v.split)
        return Error{ErrCode::ModelMismatch, err, "Cannot compile tokenizer expression"};
    return t;
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "Tokenizer allocation"};
}

Result<std::vector<int32_t>> QwenTokenizer::encode(std::string_view s) const try {
    if (!vocab_)
        return Error{ErrCode::InvalidArg, 0, "Tokenizer not loaded"};
    std::vector<int32_t> ids;
    std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> data(
        pcre2_match_data_create_from_pattern(vocab_->split.get(), nullptr), pcre2_match_data_free);
    if (!data)
        return Error{ErrCode::OutOfMemory, 0, "Tokenizer scratch"};
    for (size_t start = 0; start < s.size();) {
        int rc = pcre2_match(vocab_->split.get(), reinterpret_cast<PCRE2_SPTR>(s.data()), s.size(), start,
                             PCRE2_ANCHORED | (start ? PCRE2_NO_UTF_CHECK : 0), data.get(), nullptr);
        if (rc <= 0)
            return Error{ErrCode::InvalidArg, rc, "Invalid UTF-8 prompt"};
        auto offsets = pcre2_get_ovector_pointer(data.get());
        vocab_->merge(s.substr(start, offsets[1] - start), ids);
        start = offsets[1];
    }
    return ids;
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "Token sequence"};
}

Result<std::vector<int32_t>> QwenTokenizer::chat(std::string_view user, bool thinking) const {
    std::vector<int32_t> out;
    auto append = [&](std::string_view text) -> Result<void> {
        auto ids = encode(text);
        if (!ids.ok())
            return ids.error();
        out.insert(out.end(), ids.value().begin(), ids.value().end());
        return {};
    };
    out.push_back(248045);
    for (auto text : {std::string_view("user\n"), user})
        if (auto r = append(text); !r.ok())
            return r.error();
    out.push_back(248046);
    if (auto r = append("\n"); !r.ok())
        return r.error();
    out.push_back(248045);
    if (auto r = append("assistant\n"); !r.ok())
        return r.error();
    out.push_back(248068);
    if (!thinking)
        out.push_back(248069);
    return out;
}

Result<std::string_view> QwenTokenizer::decode(int32_t id) const {
    if (vocab_ && id >= 0 && size_t(id) < vocab_->bytes.size())
        return std::string_view(vocab_->bytes[id]);
    using namespace std::literals;
    switch (id) {
    case 248058:
        return "<tool_call>"sv;
    case 248059:
        return "</tool_call>"sv;
    case 248068:
        return "<think>"sv;
    case 248069:
        return "</think>"sv;
    default:
        return Error{ErrCode::ModelMismatch, 0, "Non-text Qwen output token " + std::to_string(id)};
    }
}
} // namespace tiinyqwen
