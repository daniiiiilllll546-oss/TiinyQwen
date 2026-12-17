#include "tiinyqwen/spec/speculative_loop.hpp"
#include "tiinyqwen/backend/xh2_hal_backend.hpp"
#include "tiinyqwen/core/model_config.hpp"
#include "tiinyqwen/core/topology.hpp"
#include "tiinyqwen/cpu_tail/cpu_tail_executor.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <numeric>

namespace tiinyqwen {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
Error invalid(std::string message) { return {ErrCode::InvalidArg, 0, std::move(message)}; }
#define CHECK(call)                                                                                          \
    do {                                                                                                     \
        auto result = (call);                                                                                \
        if (!result.ok())                                                                                    \
            return result.error();                                                                           \
    } while (false)

// One invocation owns its transient IO until the stream has completed.
// Persistent KV and weights are bound separately by the session owner.
struct Invocation {
    DeviceBackend &device;
    ModuleHandle mod;
    StreamHandle stream;
    std::vector<BufferHandle> owned;
    std::vector<std::pair<BufferHandle, std::span<std::byte>>> reads;
    Invocation(const LoopBindings &b, ModuleHandle m) : device(*b.backend), mod(m), stream(b.stream) {}
    ~Invocation() {
        for (auto h : owned)
            (void)device.free_buffer(h);
    }
    template <class T> Result<void> input(std::string_view name, std::span<const T> x) {
        auto r = device.alloc_device_buffer(x.size_bytes());
        if (!r.ok())
            return r.error();
        owned.push_back(r.value());
        CHECK(device.copy_h2d(r.value(), 0, std::as_bytes(x)));
        return device.bind_dev_input(mod, name, r.value());
    }
    template <class T> Result<void> output(std::string_view name, std::span<T> x) {
        auto r = device.alloc_device_buffer(x.size_bytes());
        if (!r.ok())
            return r.error();
        owned.push_back(r.value());
        reads.emplace_back(r.value(), std::as_writable_bytes(x));
        return device.bind_dev_output(mod, name, r.value());
    }
    Result<void> run() {
        CHECK(device.enqueue_run(mod, stream));
        CHECK(device.sync_stream(stream));
        for (auto &[buf, host] : reads)
            CHECK(device.copy_d2h(host, buf, 0));
        return {};
    }
};
} // namespace
SpeculativeLoop::SpeculativeLoop(LoopBindings b, uint64_t seed) : b_(std::move(b)), random_(seed) {}
Result<void> SpeculativeLoop::draft(int32_t anchor, std::span<const int32_t> history,
                                    std::span<int32_t> drafts, StepStats &stats) {
    if (drafts.empty())
        return {};
    if (b_.propose)
        return b_.propose(anchor, history, drafts);
    if (!b_.drafter.id) {
        // Prompt lookup. Prefer longer and more recent exact suffixes.
        std::fill(drafts.begin(), drafts.end(), anchor);
        for (size_t n = std::min<size_t>(history.size(), 8);; --n) {
            for (size_t i = history.size(); i > n; --i) {
                if (history[i - 1] == anchor && i < history.size() &&
                    std::equal(history.end() - n, history.end(), history.begin() + i - 1 - n)) {
                    std::copy_n(history.begin() + i, std::min(drafts.size(), history.size() - i),
                                drafts.begin());
                    return {};
                }
            }
            if (!n)
                break;
        }
        return {};
    }
    Invocation module(b_, b_.drafter);
    std::array<int32_t, 8> masked;
    masked.fill(b_.draft_config.mask_token_id);
    masked[0] = anchor;
    CHECK(module.input<int32_t>("tokens", masked));
    if (b_.fixed_width) {
        const int32_t pos = history.size();
        CHECK(module.input<int32_t>("base_pos", {&pos, 1}));
        if (b_.tap_width) {
            const auto stride = 5 * b_.tap_width;
            const int32_t count = taps_.size() / stride;
            if (count > 8)
                return invalid("Invalid draft tap count");
            std::vector<uint16_t> padded(8 * stride);
            std::copy(taps_.begin(), taps_.end(), padded.begin());
            CHECK(module.input<uint16_t>("taps", padded));
            CHECK(module.input<int32_t>("tap_count", {&count, 1}));
        }
    } else if (!taps_.empty())
        CHECK(module.input<uint16_t>("taps", taps_));
    std::array<int32_t, 7> path{};
    if (b_.selector) {
        std::array<int32_t, 112> ids{};
        std::array<float, 112> unary{};
        std::array<uint16_t, 7 * 256> gates{};
        CHECK(module.output<int32_t>("top16_ids", ids));
        CHECK(module.output<float>("top16_logits", unary));
        CHECK(module.output<uint16_t>("gates", gates));
        CHECK(module.run());
        auto t = Clock::now();
        path.fill(-1);
        b_.selector->select_path(anchor, ids, unary, gates, path);
        stats.selector_us = 1000 * elapsed(t);
    } else {
        CHECK(module.output<int32_t>("draft_tokens", path));
        CHECK(module.run());
    }
    std::copy_n(path.begin(), drafts.size(), drafts.begin());
    return {};
}
Result<void> SpeculativeLoop::verify(std::span<const int32_t> tokens, std::span<const int32_t> history,
                                     StepStats &stats) {
    const auto requested = tokens.size();
    if (!requested || b_.fixed_width > 8 || (b_.fixed_width && b_.fixed_width < requested))
        return invalid("Verifier width mismatch");
    std::array<int32_t, 8> padded{};
    if (b_.fixed_width) {
        std::copy(tokens.begin(), tokens.end(), padded.begin());
        tokens = std::span(padded).first(b_.fixed_width);
    }
    const auto B = tokens.size();
    staged_width_ = B;
    if (!b_.backend || !b_.ring || !B || B > 8 || !b_.vocab || history.size() > UINT32_MAX - B ||
        std::any_of(tokens.begin(), tokens.end(),
                    [&](int32_t x) { return x < 0 || uint32_t(x) >= b_.vocab; }))
        return invalid("Invalid verifier inputs");
    auto &d = *b_.backend;
    auto &q = b_.qsa_config;
    const uint32_t pos = history.size();
    if (b_.kv_row_bytes) {
        if (b_.hot_kv.empty() || b_.hot_kv.size() > 64 || b_.kv_row_bytes > (1u << 20) ||
            (b_.qsa && (b_.hot_kv.size() != q.dnpu_qsa_layers || b_.hot_kv.size() != b_.kv_archive.size())))
            return invalid("Inconsistent KV bindings");
        kv_updates_.resize(b_.kv_row_bytes * B * b_.hot_kv.size());
        if (b_.qsa && block_ids_.empty())
            block_ids_.assign(q.block_budget * b_.hot_kv.size(), -1);
    }
    if (b_.qsa) {
        if (q.block_budget > 512 || q.local_ring_tokens > 504 || q.head_dim > 4096 || q.num_qsa_layers > 64 ||
            q.num_q_heads > 64 || q.dnpu_qsa_layers > q.num_qsa_layers)
            return invalid("Invalid scan dimensions");
        if (pos != b_.qsa->committed_tokens())
            return invalid("QSA and recurrent state out of sync");
        if (!queries_.empty()) {
            auto t = Clock::now();
            auto ops = b_.qsa->run_lookahead_scan_8x_a720(queries_, pos);
            if (!ops.ok())
                return ops.error();
            stats.qsa_scan_ms = elapsed(t);
            t = Clock::now();
            if (!ops.value().empty())
                CHECK(b_.qsa->admit_delta_dma(d, ops.value(), b_.hot_kv, b_.stream));
            if (b_.kv_row_bytes)
                for (auto op : ops.value())
                    block_ids_[op.qsa_layer_idx * q.block_budget + op.hot_slot_block_idx] =
                        op.global_block_id;
            stats.delta_dma_ms = elapsed(t);
        }
        keys_.resize(B * q.num_qsa_layers * q.head_dim);
    }
    pending_queries_.resize(keys_.size() * q.num_q_heads);
    auto &queries = pending_queries_;
    auto t = Clock::now();
    logits_.resize(B * b_.vocab);
    if (b_.evaluate) {
        CHECK(b_.evaluate(pos, tokens, logits_, keys_, queries, kv_updates_));
    } else {
        Invocation mod(b_, b_.verify);
        CHECK(b_.ring->bind_for_verify(d, b_.verify, B));
        CHECK(mod.input<int32_t>("tokens", tokens));
        if (b_.kv_row_bytes) {
            const int32_t base = pos;
            CHECK(mod.input<int32_t>("base_pos", {&base, 1}));
            if (b_.qsa)
                CHECK(mod.input<int32_t>("qsa_blocks", block_ids_));
            CHECK(mod.output<std::byte>("kv_updates", kv_updates_));
        }
        std::vector<uint16_t> embeddings, residual;
        if (b_.ple) {
            embeddings.resize(B * 16 * b_.ple_dim);
            std::array<int32_t, 2> prev{pos >= 2 ? history[pos - 2] : b_.eos, pos ? history.back() : b_.eos};
            CHECK(b_.ple->gather_batch_fp16(tokens, prev, embeddings));
            CHECK(mod.input<uint16_t>("ple_embeddings", embeddings));
        }
        if (b_.qsa) {
            CHECK(mod.output<uint16_t>("raw_keys", keys_));
            CHECK(mod.output<uint16_t>("raw_queries", queries));
        }
        std::vector<uint16_t> prefix_taps;
        if (b_.tap_width) {
            if (b_.tap_width > 10240 || (b_.tail && b_.tap_width != 2560))
                return invalid("Invalid tap width");
            prefix_taps.resize(B * (b_.tail ? 3 : 5) * b_.tap_width);
            CHECK(mod.output<uint16_t>("taps", prefix_taps));
        }
        if (b_.tail) {
            residual.resize(B * 10240);
            CHECK(mod.output<uint16_t>("r_alpha", residual));
        } else
            CHECK(mod.output<float>("logits", logits_));
        CHECK(mod.run());
        if (b_.tail) {
            std::vector<uint16_t> norm(B * 2560);
            pending_taps_.resize(B * 2 * 2560);
            CHECK(b_.tail->forward_tail_block(std::span(residual).first(requested * 10240), pos, requested,
                                              std::span(norm).first(requested * 2560),
                                              std::span(pending_taps_).first(requested * 5120)));
            Invocation head(b_, b_.lm_head);
            CHECK(head.input<uint16_t>("hidden", norm));
            CHECK(head.output<float>("logits", logits_));
            CHECK(head.run());
            if (b_.tap_width) {
                std::vector<uint16_t> combined(B * 5 * 2560);
                for (size_t i = 0; i < B; i++) {
                    auto dst = combined.begin() + i * 5 * 2560;
                    std::copy_n(prefix_taps.begin() + i * 3 * 2560, 3 * 2560, dst);
                    std::copy_n(pending_taps_.begin() + i * 2 * 2560, 2 * 2560, dst + 3 * 2560);
                }
                pending_taps_ = std::move(combined);
            }
        } else
            pending_taps_ = std::move(prefix_taps);
    }
    stats.verify_ms = elapsed(t);
    if (b_.qsa) {
        b_.qsa->stage_verify_raw_keys(std::span(keys_).first(requested * q.num_qsa_layers * q.head_dim), pos,
                                      requested);
        CHECK(b_.qsa->status());
    }
    return {};
}
// Publish only accepted rows. For QSA, each layer's pinned archive backs
// historical admissions as well as local ring reconstruction after a restore.
Result<void> SpeculativeLoop::publish_kv(size_t pos, size_t count, bool restoring) {
    auto row = b_.kv_row_bytes;
    if (!row)
        return {};
    auto &d = *b_.backend;
    for (size_t layer = 0; layer < b_.hot_kv.size(); ++layer) {
        std::span<const std::byte> src;
        if (!restoring)
            src = std::span(kv_updates_).subspan(layer * staged_width_ * row, count * row);
        if (!b_.qsa) {
            if (restoring)
                return invalid("Dense KV needs a separate checkpoint");
            CHECK(d.copy_h2d(b_.hot_kv[layer], pos * row, src));
            continue;
        }
        auto host = b_.kv_archive[layer];
        if (pos + count > host.size / row)
            return invalid("KV archive exhausted");
        auto ptr = d.map_host_ptr(host);
        if (!ptr.ok())
            return ptr.error();
        auto rows = static_cast<std::byte *>(ptr.value()) + pos * row;
        if (!restoring)
            std::memcpy(rows, src.data(), src.size());
        size_t local = b_.qsa_config.block_budget * 4;
        for (size_t done = 0; done < count;) {
            auto slot = (pos + done) % 512;
            auto n = std::min(count - done, 512 - slot);
            CHECK(d.copy_h2d(b_.hot_kv[layer], (local + slot) * row, {rows + done * row, n * row}));
            done += n;
        }
    }
    return {};
}
Result<void> SpeculativeLoop::commit(std::span<const int32_t> accepted, std::vector<int32_t> &history) {
    const auto count = accepted.size();
    if (history.capacity() - history.size() < count)
        history.reserve(std::max(history.size() + count, 2 * history.capacity()));
    CHECK(publish_kv(history.size(), count));
    if (b_.qsa) {
        const auto stride =
            size_t(b_.qsa_config.num_qsa_layers) * b_.qsa_config.head_dim * b_.qsa_config.num_q_heads;
        queries_.assign(pending_queries_.begin() + (count - 1) * stride,
                        pending_queries_.begin() + count * stride);
        b_.qsa->commit_accepted_keys(history.size(), count);
        CHECK(b_.qsa->status());
    }
    if (!pending_taps_.empty()) {
        size_t stride = b_.tap_width ? 5 * b_.tap_width : 2 * 2560;
        taps_.assign(pending_taps_.begin(), pending_taps_.begin() + count * stride);
    }
    if (b_.tail)
        b_.tail->commit_tail_gdn_ring(count - 1);
    b_.ring->commit_accepted(count - 1);
    history.insert(history.end(), accepted.begin(), accepted.end());
    return {};
}
Result<void> SpeculativeLoop::checkpoint(std::span<const int32_t> history, int32_t next_anchor) {
    if (!b_.backend || !b_.ring || !b_.cache || !b_.qsa || b_.tail ||
        b_.qsa->committed_tokens() != history.size())
        return invalid("Checkpoint needs synchronized device state, QSA and cache");
    // Opaque uint16 continuation record. Preserve exact tap and query bits.
    auto record = queries_;
    record.insert(record.end(), taps_.begin(), taps_.end());
    return b_.cache->insert_turn_checkpoint(*b_.backend, history, *b_.ring, b_.draft_kv, record, *b_.qsa,
                                            next_anchor);
}
Result<PrefixMatchResult> SpeculativeLoop::restore_prefix(std::span<const int32_t> prompt,
                                                          std::vector<int32_t> &history) {
    if (!b_.backend || !b_.ring || !b_.cache || !b_.qsa || b_.tail)
        return invalid("Restore needs device state, QSA and cache");
    auto hit = b_.cache->match_and_restore(*b_.backend, prompt, *b_.ring, *b_.qsa, b_.draft_kv, b_.stream);
    if (!hit.ok() || !hit.value().restored_ckpt_tokens)
        return hit;
    const auto &q = b_.qsa_config;
    size_t n = size_t(q.num_qsa_layers) * q.num_q_heads * q.head_dim;
    auto record = b_.cache->restored_anchor_wide_residual_bf16();
    if (record.size() < n || b_.qsa->committed_tokens() != hit.value().restored_ckpt_tokens)
        return Error{ErrCode::ModelMismatch, 0, "Missing QSA continuation state"};
    block_ids_.clear();
    if (b_.kv_row_bytes) {
        const size_t pos = hit.value().restored_ckpt_tokens;
        size_t count = std::min<size_t>(pos, b_.qsa_config.local_ring_tokens + 3);
        CHECK(publish_kv(pos - count, count, true));
    }
    queries_.assign(record.begin(), record.begin() + n);
    taps_.assign(record.begin() + n, record.end());
    std::vector<int32_t> recovered(prompt.begin(), prompt.begin() + hit.value().restored_ckpt_tokens);
    history.swap(recovered);
    return hit;
}
Result<void> SpeculativeLoop::prefill(std::span<const int32_t> prefix, std::vector<int32_t> &history) {
    if (!b_.width || b_.width > 8)
        return invalid("Invalid prefill width");
    while (!prefix.empty()) {
        constexpr size_t interval = RadixCacheConfig::kCheckpointIntervalTokens;
        size_t width = std::min<size_t>(b_.width, prefix.size());
        if (b_.cache)
            width = std::min(width, interval - history.size() % interval);
        auto chunk = prefix.first(width);
        StepStats stats;
        if (b_.drafter.id && b_.fixed_width && !taps_.empty()) {
            std::array<int32_t, 7> ignored{};
            CHECK(draft(chunk.front(), history, ignored, stats));
        }
        CHECK(verify(chunk, history, stats));
        CHECK(commit(chunk, history));
        prefix = prefix.subspan(chunk.size());
        if (b_.cache && history.size() % interval == 0 && !prefix.empty())
            CHECK(checkpoint(history, prefix.front()));
    }
    return {};
}
Result<int32_t> SpeculativeLoop::sample(std::span<const float> scores, float temp, float p, uint32_t k) {
    if (std::any_of(scores.begin(), scores.end(), [](float x) { return std::isnan(x) || x == INFINITY; }))
        return invalid("Invalid logits");
    const auto best = std::max_element(scores.begin(), scores.end());
    if (!std::isfinite(*best))
        return invalid("No valid token");
    if (temp == 0)
        return int32_t(best - scores.begin());
    std::vector<int32_t> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);
    if (!k || k > ids.size())
        k = ids.size();
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(),
                      [&](auto a, auto b) { return scores[a] == scores[b] ? a < b : scores[a] > scores[b]; });
    std::vector<double> weights(k);
    double sum = 0;
    for (unsigned i = 0; i < k; i++)
        sum += weights[i] = std::exp((double(scores[ids[i]]) - *best) / temp);
    unsigned keep = 0;
    for (double rem = sum * p; rem > 0 && keep < k;)
        rem -= weights[keep++];
    return ids[std::discrete_distribution<size_t>(weights.begin(), weights.begin() + keep)(random_)];
}
Result<StepStats> SpeculativeLoop::step_greedy_or_sampled(int32_t &anchor, std::vector<int32_t> &history,
                                                          float temp, float p, uint32_t k) {
    if (!b_.backend || !b_.ring || !b_.width || b_.width > 8 || !std::isfinite(temp) || temp < 0 ||
        !(p > 0 && p <= 1) || anchor < 0 || uint32_t(anchor) >= b_.vocab)
        return invalid("Invalid session or decoding parameters");
    StepStats stats;
    const auto width=b_.adaptive?std::min(controller_.width,b_.width):b_.width;
    stats.verify_width = width;
    std::array<int32_t, 8> block{anchor};
    auto tokens = std::span(block).first(width);
    auto start = Clock::now();
    if (tokens.size() == 1 && b_.drafter.id && b_.fixed_width) {
        std::array<int32_t, 7> ignored{};
        CHECK(draft(anchor, history, ignored, stats));
    } else
        CHECK(draft(anchor, history, tokens.subspan(1), stats));
    stats.draft_ms = elapsed(start);
    CHECK(verify(tokens, history, stats));
    // Draw only at reachable positions. This coupling with the target RNG
    // preserves sampled output even with an arbitrary deterministic proposer.
    for (unsigned i = 0; i < width; i++) {
        auto picked = sample(std::span(logits_).subspan(size_t(i) * b_.vocab, b_.vocab), temp, p, k);
        if (!picked.ok())
            return picked.error();
        auto next = picked.value();
        auto stop=[&](int32_t t){return t==b_.eos || (b_.vocab==248320 && (t==248046||t==248069||t==248068));};
        if(b_.policy.fly && i+1<width && !stop(next) && !stop(tokens[i+1])){
            auto scores=std::span(logits_).subspan(size_t(i)*b_.vocab,b_.vocab);
            if(*std::max_element(scores.begin(),scores.end())-scores[tokens[i+1]]<=b_.policy.tau)
                continue;
        }
        if (next == b_.eos || (b_.vocab == 248320 && next == 248046) || i + 1 == width ||
            tokens[i + 1] != next) {
            stats.accepted_tokens = i + 1;
            CHECK(commit(tokens.first(i + 1), history));
            if(b_.adaptive)controller_.observe(width,i+1,b_.policy.waiting?b_.policy.waiting():0);
            anchor = next;
            break;
        }
    }
    return stats;
}
Result<void> run_byte_model(std::string_view checkpoint, std::string_view prompt, uint32_t max_tokens,
                            float temp, float p, uint32_t k, const std::function<bool(char)> &emit,
                            uint32_t width, VerifyPolicy policy) {
    if (prompt.empty() || !width || width > 8 || !emit)
        return invalid("Expected a prompt and width 1..8");
    auto d = create_mock_cpu_backend();
    CHECK(d->init());
    auto m = d->load_module(checkpoint, {});
    if (!m.ok())
        return m.error();
    auto input = d->get_input_descs(m.value());
    auto output = d->get_output_descs(m.value());
    if (!input.ok() || !output.ok() || input.value().size() != 2 || output.value().empty() ||
        output.value()[0].shape[1] != 257)
        return invalid("Expected a byte RNN with vocabulary 257");
    auto stream = d->create_stream();
    if (!stream.ok())
        return stream.error();
    GdnRingConfig c;
    c.num_gdn_layers = c.head_dim = c.conv_channels = c.conv_history_len = 1;
    c.num_value_heads = input.value()[1].shape[0];
    c.has_ple_conv = false;
    auto r = GdnRollbackRing::create(*d, c);
    if (!r.ok())
        return r.error();
    LoopBindings b;
    b.backend = d.get();
    b.ring = &r.value();
    b.verify = m.value();
    b.stream = stream.value();
    b.vocab = 257;
    b.eos = 256;
    b.width = width; b.policy=policy;b.adaptive=true;
    SpeculativeLoop loop(std::move(b));
    std::vector<int32_t> prefix, history;
    for (unsigned char ch : prompt)
        prefix.push_back(ch);
    auto anchor = prefix.back();
    prefix.pop_back();
    CHECK(loop.prefill(prefix, history));
    while (max_tokens) {
        loop.set_width(std::min(width, max_tokens));
        auto first = history.size();
        auto stats = loop.step_greedy_or_sampled(anchor, history, temp, p, k);
        if (!stats.ok())
            return stats.error();
        for (size_t i = first + 1; i < history.size(); i++)
            if (!emit(static_cast<char>(history[i])))
                return {};
        if (anchor == 256 || !emit(static_cast<char>(anchor)))
            break;
        max_tokens -= stats.value().accepted_tokens;
    }
    return {};
}
#undef CHECK
} // namespace tiinyqwen

namespace tiinyqwen {
namespace {
// Confine error propagation across resource construction to the manifest loader.
template <class T> T checked(Result<T> value) {
    if (!value.ok())
        throw value.error();
    if constexpr (!std::is_void_v<T>)
        return std::move(value.value());
}
template <class T> std::vector<T> sidecar(const std::string &path, size_t count) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != static_cast<std::streamoff>(count * sizeof(T)))
        throw Error{ErrCode::ModelMismatch, 0, "Missing or incorrectly sized sidecar " + path};
    std::vector<T> data(count);
    if (!in.seekg(0).read(reinterpret_cast<char *>(data.data()), count * sizeof(T)))
        throw Error{ErrCode::IoError, errno, "Short read " + path};
    return data;
}
} // namespace
Result<void> run_qwen_session(std::string_view manifest, std::string_view prompt, uint32_t limit, float temp,
                              float p, uint32_t k, const std::function<bool(char)> &emit, uint32_t width,
                              bool thinking, SessionUsage *usage, uint32_t thinking_limit, VerifyPolicy policy, TokenSink tokens_out) try {
    if (!width || width > 8 || !limit || !emit || prompt.empty())
        return invalid("Invalid generation request");
    const std::filesystem::path file(manifest);
    std::ifstream in(file);
    if (!in)
        return Error{ErrCode::IoError, errno, "Cannot open session manifest"};
    const auto doc = nlohmann::json::parse(in);
    auto path = [&](const char *key) {
        return (file.parent_path() / doc.at(key).get<std::string>()).string();
    };
    auto target = checked(ModelConfig::load(path("config")));
    auto ctx = doc.value("context", 262144u);
    if (ctx < 8 || ctx > 262144 || ctx % 4)
        return invalid("Invalid context or packed KV width");
    auto d = create_xh2_hal_backend();
    checked(d->init());
    checked(pin_compute(0));
    auto tokenizer = checked(QwenTokenizer::load(path("tokenizer")));
    auto tokens = checked(tokenizer.chat(prompt, thinking));
    if (tokens.size() >= ctx)
        return invalid("Prompt exceeds context");
    limit = std::min(limit, ctx - uint32_t(tokens.size()));
    if (usage)
        *usage = SessionUsage{uint32_t(tokens.size())};
    int32_t anchor = tokens.back();
    tokens.pop_back();
    auto ring = checked(GdnRollbackRing::create(*d, target.ring));
    LoopBindings b;
    b.backend = d.get();
    b.ring = &ring;
    b.stream = checked(d->create_stream());
    b.fixed_width = 8;
    b.width = width; b.policy=policy;b.adaptive=true;

    auto wm = checked(d->create_weight_manager());
    auto load = [&](const char *key, std::vector<std::string> dummy = {}) {
        ModuleLoadOpts opts;
        opts.weight_mgr = wm;
        opts.dummy_input_tensors = std::move(dummy);
        opts.io_lazy_mode = true;
        return checked(d->load_module(path(key), opts));
    };
    unsigned layers = target.dnpu_layers / 4;
    std::vector<std::string> names{"state_in"};
    for (unsigned i = 0; i < layers; ++i)
        names.push_back("kv_" + std::to_string(i));
    b.verify = load("verify", names);
    auto require_output = [&](ModuleHandle mod, std::string_view name, DType dtype, size_t bytes = 0) {
        auto descriptors = checked(d->get_output_descs(mod));
        for (auto &desc : descriptors) {
            if (desc.name != name)
                continue;
            if (desc.byte_size && (!bytes || bytes == desc.byte_size) && dtype == desc.dtype)
                return desc.byte_size;
            break;
        }
        throw Error{ErrCode::ModelMismatch, 0, "Missing or incompatible device output " + std::string(name)};
    };
    const size_t total = require_output(b.verify, "kv_updates", DType::UINT8);
    const auto row = total / (layers * 8);
    if (!row || row > 65536 || row * layers * 8 != total || doc.value("kv_row_bytes", row) != row)
        return invalid("Incompatible verifier KV row width");
    b.kv_row_bytes = row;
    if (target.dnpu_layers == target.layers)
        require_output(b.verify, "logits", DType::FP32, size_t(8) * b.vocab * 4);
    else
        require_output(b.verify, "r_alpha", DType::FP16, 8 * 10240 * 2);
    if (target.qsa) {
        require_output(b.verify, "raw_keys", DType::FP16, 8 * layers * 128 * 2);
        require_output(b.verify, "raw_queries", DType::FP16, 8 * layers * 4 * 128 * 2);
    }
    for (unsigned i = 1; i <= 8; i++)
        require_output(b.verify, "state_out_" + std::to_string(i), DType::UINT8, ring.slot_byte_size());
    auto alloc = [&](size_t n) {
        auto h = checked(d->alloc_device_buffer(n));
        checked(d->memset_device(h, 0, n));
        return h;
    };
    for (unsigned i = 0; i < layers; ++i) {
        auto kv = alloc(row * (target.qsa ? QsaIndexerConfig::kHotWindowTokens : ctx));
        b.hot_kv.push_back(kv);
        checked(d->bind_dev_input(b.verify, names[i + 1], kv));
    }
    std::optional<IndexShareQsaIndexer> index;
    std::optional<PleTableStore> ple;
    std::optional<CpuTailExecutor> tail;
    std::optional<CandidateSelector> selector;
    if (target.ple) {
        auto format=doc.value("ple_format","IQ4_NL");
        if(format=="Q8_0") target.ple->storage_dtype=DType::Q8_0;
        else if(format=="Q4_0") target.ple->storage_dtype=DType::Q4_0;
        else if(format=="FP16") target.ple->storage_dtype=DType::FP16;
        else if(format=="BF16") target.ple->storage_dtype=DType::BF16;
        else if(format!="IQ4_NL") return invalid("Unknown PLE format");
        target.ple->use_mmap=doc.value("ple_mmap",false);
        target.ple->prefault=doc.value("ple_prefault",false);
        ple = checked(PleTableStore::open(path("ple"), *target.ple));
        b.ple = &*ple;
        b.ple_dim = target.ple->head_dim;
    }
    if (target.qsa) {
        b.qsa_config = *target.qsa;
        // The CPU tail computes the other four QSA layers locally.
        b.qsa_config.num_qsa_layers = layers;
        b.qsa_config.max_context_tokens = ctx;
        index = checked(IndexShareQsaIndexer::create(*d, b.qsa_config));
        b.qsa = &*index;
        auto n = layers * b.qsa_config.head_dim;
        checked(
            index->set_norm_weights(sidecar<float>(path("q_norm"), n), sidecar<float>(path("k_norm"), n)));
        for (unsigned i = 0; i < layers; ++i)
            b.kv_archive.push_back(checked(d->alloc_pinned_host_buffer(row * ctx)));
        checked(index->bind_kv_archive(b.kv_archive, row * 4));
    }
    if (target.dnpu_layers < target.layers) {
        tail = checked(CpuTailExecutor::open(path("tail")));
        b.tail = &*tail;
        b.lm_head = load("lm_head");
        require_output(b.lm_head, "logits", DType::FP32, size_t(8) * b.vocab * 4);
    }
    if (doc.contains("drafter")) {
        b.draft_config = checked(load_drafter_config(path("draft_config")));
        b.tap_width = target.hidden_size;
        b.drafter = load("drafter", {"draft_kv"});
        auto bytes = require_output(b.drafter, "draft_kv_out", DType::UINT8);
        require_output(b.verify, "taps", DType::FP16, 8 * (b.tail ? 3 : 5) * b.tap_width * 2);
        if (!bytes || bytes > m50_usable_ddr || doc.value("draft_kv_bytes", bytes) != bytes)
            return invalid("Invalid draft KV size");
        b.draft_kv = alloc(bytes);
        checked(d->bind_dev_input(b.drafter, "draft_kv", b.draft_kv));
        checked(d->bind_dev_output(b.drafter, "draft_kv_out", b.draft_kv));
        if (b.draft_config.selector_rank) {
            require_output(b.drafter, "top16_ids", DType::INT32, 7 * 16 * 4);
            require_output(b.drafter, "top16_logits", DType::FP32, 7 * 16 * 4);
            require_output(b.drafter, "gates", DType::FP16, 7 * 256 * 2);
            auto n = size_t(b.vocab) * b.draft_config.selector_rank;
            selector = checked(CandidateSelector::create(sidecar<uint16_t>(path("pred"), n),
                                                         sidecar<uint16_t>(path("succ"), n)));
            b.selector = &*selector;
        } else
            require_output(b.drafter, "draft_tokens", DType::INT32, 7 * 4);
    }
    SpeculativeLoop loop(std::move(b));
    std::vector<int32_t> history;
    checked(loop.prefill(tokens, history));
    if (thinking && !tokens_out)
        for (char c : std::string_view("<think>"))
            if (!emit(c))
                return {};
    while (limit) {
        loop.set_width(std::min(width, limit));
        size_t first = history.size();
        auto stats = checked(loop.step_greedy_or_sampled(anchor, history, temp, p, k));
        for (size_t i = first + 1; i <= history.size(); i++) {
            int32_t token = i == history.size() ? anchor : history[i];
            if (token == 248044 || token == 248046)
                return {};
            if (token == 248069)
                thinking = false;
            if (thinking && !thinking_limit) {
                if (usage)
                    usage->hit_limit = true;
                return {};
            }
            if (thinking)
                --thinking_limit;
            if (usage)
                ++usage->generated_tokens;
            if(tokens_out && (token==248069 || token==248068)){
              if(!tokens_out(token,{}))return {};
              continue;
            }
            auto text = checked(tokenizer.decode(token));
            if(tokens_out){if(!tokens_out(token,text))return {};continue;}
            for (char c : text)
                if (!emit(c))
                    return {};
        }
        limit -= stats.accepted_tokens;
    }
    if (usage)
        usage->hit_limit = true;
    return {};
} catch (const Error &e) {
    return e;
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "Session memory limit"};
} catch (const std::exception &e) {
    return Error{ErrCode::ModelMismatch, 0, e.what()};
}
} // namespace tiinyqwen
