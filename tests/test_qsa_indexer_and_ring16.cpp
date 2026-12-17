#include <cstdio>
#include "tiinyqwen/qsa/index_share_qsa_indexer.hpp"
#include "tiinyqwen/core/types.hpp"

#include <algorithm>
#include <cassert>
#include <random>

using namespace tiinyqwen;
static_assert(QsaIndexerConfig::kPendingRawRingSlots == 16);

static void check_ring(DeviceBackend& backend) {
    QsaIndexerConfig cfg;
    cfg.num_qsa_layers = 3;
    cfg.dnpu_qsa_layers = 2;
    cfg.max_context_tokens = 128;
    const auto width = cfg.head_dim * cfg.num_qsa_layers;
    auto reference = IndexShareQsaIndexer::create(backend, cfg);
    auto verify = IndexShareQsaIndexer::create(backend, cfg);
    assert(reference.ok() && verify.ok());
    auto& a = reference.value();
    auto& b = verify.value();

    std::mt19937 rng(1234);
    std::vector<uint16_t> tokens(cfg.max_context_tokens * width);
    for (auto& x : tokens) x = to_fp16(float(int(rng() % 10001) - 5000) * 0.001f);
    const auto sequence = std::span(tokens);
    std::vector<float> q(width, 0.25f), k(width, -0.5f);
    assert(a.set_norm_weights(q, k).ok());
    assert(b.set_norm_weights(q, k).ok());
    const auto append = [&](IndexShareQsaIndexer& x, unsigned pos, unsigned count) {
        for (auto i = pos; i < pos + count; ++i) {
            x.stage_verify_raw_keys(sequence.subspan(i * width, width), i, 1);
            x.commit_accepted_keys(i, 1);
            assert(x.status().ok());
        }
    };
    for (unsigned offset = 0; offset < 4; ++offset) {
        for (unsigned accepted_drafts = 0; accepted_drafts < 8; ++accepted_drafts) {
            a.reset();
            b.reset();
            const auto base = 28 + offset; // span the wrap at position 32
            const auto accepted = 1 + accepted_drafts;
            append(a, 0, base + accepted);
            append(b, 0, base);
            auto view = sequence.subspan(base * width, width * 8);
            std::vector<uint16_t> block(view.begin(), view.end());
            std::fill(block.begin() + accepted * width, block.end(), to_fp16(-1234));
            b.stage_verify_raw_keys(block, base, 8);
            b.commit_accepted_keys(base, accepted);
            assert(a.snapshot().value() == b.snapshot().value());

            // Uncommitted keys must have no effect on a checkpoint.
            const auto next = base + accepted;
            auto snap = b.snapshot();
            b.stage_verify_raw_keys(block, next, 8);
            assert(b.snapshot().value() == snap.value());
            b.commit_accepted_keys(next, 0);
            b.reset();
            assert(b.restore(snap.value()).ok());
            append(a, next, 17);
            append(b, next, 17);
            for (unsigned layer = 0; layer < cfg.num_qsa_layers; ++layer)
                assert(std::ranges::equal(a.pooled_keys(layer), b.pooled_keys(layer)));
            assert(a.snapshot().value() == b.snapshot().value());
        }
    }
    assert(!b.set_norm_weights(q, k).ok());
    const auto before = b.snapshot();
    assert(!b.restore(std::span(before.value()).subspan(1)).ok());
    assert(b.snapshot().value() == before.value());
    b.stage_verify_raw_keys(sequence.first(width), b.committed_tokens(), 8);
    assert(!b.status().ok());
    assert(!b.snapshot().ok());
}

static void check_scan_and_dma(DeviceBackend& backend) {
    QsaIndexerConfig cfg;
    cfg.num_qsa_layers = cfg.dnpu_qsa_layers = 1;
    cfg.head_dim = 16;
    cfg.rotary_dim = 0;
    cfg.block_budget = 2;
    cfg.local_ring_tokens = 4;
    cfg.max_context_tokens = 32;
    auto index = IndexShareQsaIndexer::create(backend, cfg);
    assert(index.ok());
    auto& x = index.value();

    // Five groups with distinct one-hot directions. The last is local.
    std::array<uint16_t, 4 * 16> keys{};
    for (unsigned group = 0; group < 5; ++group) {
        keys.fill(0);
        for (unsigned i = 0; i < 4; ++i) keys[16 * i + group] = to_fp16(i + 1);
        x.stage_verify_raw_keys(keys, group * 4, 4);
        x.commit_accepted_keys(group * 4, 4);
        assert(x.status().ok());
    }
    auto pooled = x.pooled_keys(0);
    assert(pooled.size() == 5 * 16);
    for (unsigned i = 0; i < pooled.size(); ++i)
        assert(pooled[i] == (i / 16 == i % 16 ? 0x48 : 0)); // E4M3(4.0)

    std::array<uint16_t, 4 * 16> q{};
    q[2] = to_fp16(4);
    q[0] = to_fp16(1);
    q[4] = to_fp16(8);
    auto ops = x.run_lookahead_scan_8x_a720(q, 20);
    assert(ops.ok() && ops.value().size() == 2);
    assert(ops.value()[0].global_block_id == 2 && ops.value()[1].global_block_id == 0);
    assert(!x.run_lookahead_scan_8x_a720(q, 21).ok());

    const auto host = backend.alloc_pinned_host_buffer(4096);
    const auto device = backend.alloc_device_buffer(4096);
    const auto stream = backend.create_stream();
    assert(host.ok() && device.ok() && stream.ok());
    auto mapped = backend.map_host_ptr(host.value());
    assert(mapped.ok());
    auto data = static_cast<std::byte*>(mapped.value());
    for (unsigned i = 0; i < 8; ++i) std::fill_n(data + i * 64, 64, std::byte(i + 1));
    const std::array views{device.value()};
    assert(!x.admit_delta_dma(backend, ops.value(), views, stream.value()).ok());
    assert(x.bind_kv_archive(std::array{host.value()}, 64).ok());
    assert(x.admit_delta_dma(backend, ops.value(), views, stream.value()).ok());
    assert(x.run_lookahead_scan_8x_a720(q, 20).value().empty());

    // Retain block 2, replace block 0 in slot 1 with block 1.
    q[16 + 1] = to_fp16(1);
    ops = x.run_lookahead_scan_8x_a720(q, 20);
    assert(ops.ok() && ops.value().size() == 1);
    assert(ops.value()[0].global_block_id == 1 && ops.value()[0].hot_slot_block_idx == 1);
    assert(x.admit_delta_dma(backend, ops.value(), views, stream.value()).ok());
    std::array<std::byte, 128> dest{};
    assert(backend.copy_d2h(dest, device.value(), 0, stream.value()).ok());
    assert(backend.sync_stream(stream.value()).ok());
    for (unsigned i = 0; i < 128; ++i) assert(dest[i] == std::byte(i < 64 ? 3 : 2));

    auto saved = x.snapshot();
    assert(x.restore(saved.value()).ok());
    assert(x.run_lookahead_scan_8x_a720(q, 20).value().size() == 2);
    assert(backend.free_buffer(host.value()).ok());
    assert(backend.free_buffer(device.value()).ok());
}

int main() {
    std::mt19937 rng(914);
    float worst=0;
    for(int i=0;i<2048;++i) {
        std::array<uint8_t,128> key;
        std::array<uint16_t,512> q;
        for(auto& v:key) v=(rng()%89) | (rng()&128);
        for(auto& v:q) v=to_fp16((int(rng()%8192)-4096)*0x1p-10f);
        float ref=0;
        for(int h=0;h<4;++h) {
            float dot=0;
            for(int j=0;j<128;++j) {
                int e=(key[j]>>3)&15, m=key[j]&7;
                float k=std::ldexp(float(e?8+m:m),std::max(1,e)-18);
                dot+=(key[j]&128?-k:k)*from_fp16(q[128*h+j]);
            }
            ref+=std::max(0.f,dot);
        }
        worst=std::max(worst,std::abs(ref-qsa_score(key,q)));
    }
    std::printf("QSA 2048 scalar comparisons max_abs_error=%.9g\n",worst);
    assert(worst<1e-6f);
    auto backend = create_mock_cpu_backend();
    assert(backend->init().ok());
    check_ring(*backend);
    check_scan_and_dma(*backend);
}
