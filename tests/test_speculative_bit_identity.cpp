#include "tiinyqwen/cache/hybrid_radix_cache.hpp"
#include "tiinyqwen/core/types.hpp"
#include "tiinyqwen/spec/speculative_loop.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <unistd.h>
using namespace tiinyqwen;
namespace {
constexpr unsigned V = 19;
struct State {
    float matrix[2][2];
    uint16_t conv[12], ple[36];
};
static_assert(sizeof(State) == 112);
struct Trace {
    std::vector<int32_t> history;
    int32_t anchor = 3;
    std::vector<std::byte> state, index;
    bool operator==(const Trace &) const = default;
};

// Small gated delta cell with real causal convolution and dilated PLE history.
// The target prediction depends on all three state components.
void advance(State &s, int token, std::span<float> logits, std::span<uint16_t> key,
             std::span<uint16_t> query) {
    std::array<float, 4> x{}, filtered{}, y{};
    std::array<float, 36> history{};
    std::array<float, 16> taps{};
    for (unsigned i = 0; i < 4; i++) {
        x[i] = std::sin(float((1 + token) * (i + 1)));
        filtered[i] = x[i];
        for (unsigned j = 0; j < 3; j++)
            filtered[i] += from_fp16(s.conv[4 * j + i]) * (j + 1) * .125f;
    }
    std::move(s.conv + 4, s.conv + 12, s.conv);
    std::transform(x.begin(), x.end(), s.conv + 8, to_fp16);
    std::transform(s.ple, s.ple + 36, history.begin(), from_fp16);
    for (unsigned i = 0; i < 16; i++)
        taps[i] = (i + 1) * .03f;
    assert(ple_conv4_silu(history, x, taps, 1, y).ok());
    std::transform(history.begin(), history.end(), s.ple, to_fp16);
    float score = 0;
    for (unsigned i = 0; i < 2; i++) {
        float err = filtered[2 + i];
        for (unsigned j = 0; j < 2; j++)
            err -= s.matrix[i][j] * filtered[j];
        for (unsigned j = 0; j < 2; j++) {
            auto &m = s.matrix[i][j];
            m = .92f * m + .2f * err * filtered[j];
            score += m * x[j] + y[2 * i + j];
            key[i * 2 + j] = to_fp16(m);
            query[i * 2 + j] = to_fp16(filtered[2 * i + j]);
        }
    }
    for (unsigned i = 0; i < V; i++)
        logits[i] = std::cos(.29f * i + score * 7 + token);
}

Trace run(unsigned width, unsigned accepted, const Trace *baseline, float temperature = 0) {
    auto d = create_mock_cpu_backend();
    assert(d->init().ok());
    GdnRingConfig c;
    c.num_gdn_layers = c.num_value_heads = 1;
    c.head_dim = 2;
    c.conv_channels = c.ple_width = 4;
    auto created = GdnRollbackRing::create(*d, c);
    auto &ring = created.value();
    assert(ring.slot_byte_size() == sizeof(State));
    Trace result;
    result.state.resize(sizeof(State));
    LoopBindings b;
    b.backend = d.get();
    b.ring = &ring;
    b.width = width;
    b.vocab = V;
    // A fixed-width device verifier must ignore all padded suffix positions.
    if (baseline && accepted == 3)
        b.fixed_width = 8;
    b.stream = d->create_stream().value();
    b.kv_row_bytes = sizeof(int32_t);
    auto &qc = b.qsa_config;
    qc.num_qsa_layers = qc.dnpu_qsa_layers = qc.num_q_heads = 1;
    qc.local_ring_tokens = 16;
    qc.block_budget = 6;
    qc.max_context_tokens = 128;
    qc.head_dim = 4;
    qc.rotary_dim = 2;
    auto index = IndexShareQsaIndexer::create(*d, qc);
    assert(index.ok());
    b.qsa = &index.value();
    b.kv_archive.push_back(d->alloc_pinned_host_buffer(128 * sizeof(int32_t)).value());
    b.hot_kv.push_back(d->alloc_device_buffer((4 * qc.block_budget + 512) * sizeof(int32_t)).value());
    assert(b.qsa->bind_kv_archive(b.kv_archive, 4 * b.kv_row_bytes).ok());
    b.propose = [&](int32_t, std::span<const int32_t> previous,
                    std::span<int32_t> proposals) -> Result<void> {
        for (unsigned i = 0; i < proposals.size(); i++) {
            auto ideal = baseline->history.at(previous.size() + i + 1);
            proposals[i] = (ideal + (i == accepted)) % V;
        }
        return {};
    };
    b.evaluate = [&](uint32_t, std::span<const int32_t> tokens, std::span<float> logits,
                     std::span<uint16_t> keys, std::span<uint16_t> queries,
                     std::span<std::byte> kv) -> Result<void> {
        assert(kv.size() == tokens.size_bytes());
        std::ranges::copy(std::as_bytes(tokens), kv.begin());
        State s{};
        auto bytes = std::as_writable_bytes(std::span(&s, 1));
        assert(ring.snapshot_active_slot(*d, bytes).ok());
        for (unsigned i = 0; i < tokens.size(); i++) {
            advance(s, tokens[i], logits.subspan(i * V, V), keys.subspan(4 * i, 4),
                    queries.subspan(4 * i, 4));
            assert(d->copy_h2d(ring.step_buffer(i + 1), 0, bytes).ok());
        }
        return {};
    };
    char dir[] = "/tmp/tq-restore-XXXXXX";
    assert(mkdtemp(dir));
    auto cache = HybridRadixCache::create(*d, {0, 0, 8192, dir});
    assert(cache.ok());
    auto &store = cache.value();
    b.cache = &store;
    SpeculativeLoop loop(b);
    while (result.history.size() < 128) {
        size_t remain = 64 - result.history.size() % 64;
        auto B = std::min<unsigned>(width, remain);
        loop.set_width(B);
        auto step = loop.step_greedy_or_sampled(result.anchor, result.history, temperature);
        assert(step.ok() && step.value().accepted_tokens == std::min(B, 1 + accepted));
        if (result.history.size() == 64 && baseline) {
            assert(loop.checkpoint(result.history, result.anchor).ok());
            assert(store.stats().l3_bytes == 4096);
            for (unsigned i = 0; i < 9; i++)
                assert(d->memset_device(ring.slot_buffer(i), 0xff, sizeof(State)).ok());
            index.value().reset();
            assert(d->memset_device(b.hot_kv[0], 0xff, b.hot_kv[0].size).ok());
            if (temperature == 0)
                loop = SpeculativeLoop(b);
            // Preserve the deterministic sampling stream in the sampled test.
            auto hit = loop.restore_prefix(result.history, result.history);
            assert(hit.ok() && hit.value().restored_ckpt_tokens == 64 && ring.active_slot() == 0);
            assert(hit.value().restored_anchor_token == result.anchor);
            result.anchor = hit.value().restored_anchor_token;
            std::array<int32_t, 16> local{};
            assert(d->copy_d2h(std::as_writable_bytes(std::span(local)), b.hot_kv[0],
                               sizeof(int32_t) * (qc.block_budget * 4 + 48))
                       .ok());
            assert(std::equal(local.begin(), local.end(), result.history.begin() + 48));
            auto io = store.stats();
            assert(io.io_uring_transfers + io.direct_fallback_transfers >= 2);
        }
    }
    assert(ring.snapshot_active_slot(*d, result.state).ok());
    result.index = index.value().snapshot().value();
    auto ptr = d->map_host_ptr(b.kv_archive[0]);
    assert(ptr.ok());
    assert(
        std::equal(result.history.begin(), result.history.end(), static_cast<const int32_t *>(ptr.value())));
    assert(d->free_buffer(b.kv_archive[0]).ok());
    assert(d->free_buffer(b.hot_kv[0]).ok());
    std::filesystem::remove_all(dir);
    return result;
}
} // namespace
int main() {
    for (float temp : {0.f, .65f}) {
        auto base = run(1, 0, nullptr, temp);
        for (unsigned width : {1, 4, 8})
            for (unsigned accepted : {0, 1, 3, 7}) {
                auto trace = run(width, accepted, &base, temp);
                assert(trace == base);
            }
        std::printf(
            "128 tokens, T=%.2f: 12/12 traces, GDN, PLE and QSA states bit-identical after L3 restore\n",
            temp);
    }
}
