#include "tiinyqwen/cache/hybrid_radix_cache.hpp"
#include "tiinyqwen/core/types.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <unistd.h>

using namespace tiinyqwen;

int main() {
    auto backend = create_mock_cpu_backend(1 << 20);
    assert(backend->init().ok());
    auto stream = backend->create_stream();
    assert(stream.ok());
    auto kv = backend->alloc_device_buffer(173);
    assert(kv.ok());

    GdnRingConfig g;
    g.num_gdn_layers = g.num_value_heads = 1;
    g.head_dim = g.conv_channels = 3;
    g.ple_width = 4;
    auto ring_result = GdnRollbackRing::create(*backend, g);
    assert(ring_result.ok());
    auto &ring = ring_result.value();

    QsaIndexerConfig q;
    q.num_qsa_layers = q.dnpu_qsa_layers = q.num_q_heads = 1;
    q.head_dim = 4;
    q.rotary_dim = 2;
    q.max_context_tokens = 8192;
    auto index_result = IndexShareQsaIndexer::create(*backend, q);
    assert(index_result.ok());
    auto &index = index_result.value();

    // Deliberately leave one accepted but unpooled raw key.
    for (uint32_t pos = 0; pos < 261; ++pos) {
        std::array<uint16_t, 4> keys{to_fp16(float(pos)), to_fp16(0.5f), to_fp16(3.0f), to_fp16(-2.0f)};
        index.stage_verify_raw_keys(keys, pos, 1);
        index.commit_accepted_keys(pos, 1);
    }
    const auto saved_index = index.snapshot();
    assert(saved_index.ok());
    std::vector<int32_t> tokens(8300);
    std::iota(tokens.begin(), tokens.end(), 101);
    auto prompt = std::span(tokens);
    std::array<uint16_t, 3> residual{0x4000, 0xbc00, 0x7f80};
    char directory[] = "/tmp/tiiny-radix-XXXXXX";
    assert(mkdtemp(directory));

    RadixCacheConfig cfg;
    cfg.l1_dnpu_max_checkpoints = 1;
    cfg.l2_host_pinned_bytes = cfg.l3_nvme_quota_bytes = 4096;
    cfg.l3_nvme_dir = directory;
    auto baseline = backend->query_mem_info().value().used_bytes;
    {
        auto result = HybridRadixCache::create(*backend, cfg);
        assert(result.ok());
        auto &cache = result.value();
        auto fill = [&](uint8_t pattern) {
            ring.commit_accepted(2);
            assert(backend->memset_device(ring.step_buffer(0), pattern, ring.slot_byte_size()).ok());
            assert(backend->memset_device(kv.value(), pattern, kv.value().size).ok());
        };
        auto match = [&](size_t n) {
            auto hit =
                cache.match_and_restore(*backend, prompt.first(n), ring, index, kv.value(), stream.value());
            if (!hit.ok())
                std::fprintf(stderr, "%s (%d)\n", hit.error().message.c_str(), hit.error().vendor_status);
            assert(hit.ok());
            return hit.value();
        };
        auto verify = [&](uint8_t pattern) {
            assert(ring.active_slot() == 0);
            std::vector<std::byte> bytes(ring.slot_byte_size());
            assert(ring.snapshot_active_slot(*backend, bytes).ok());
            assert(std::ranges::all_of(bytes, [&](auto b) { return b == std::byte(pattern); }));
            bytes.resize(kv.value().size);
            assert(backend->copy_d2h(bytes, kv.value(), 0).ok());
            assert(std::ranges::all_of(bytes, [&](auto b) { return b == std::byte(pattern); }));
            assert(std::ranges::equal(cache.restored_anchor_wide_residual_bf16(), residual));
        };

        assert(!cache.insert_turn_checkpoint(*backend, {}, ring, kv.value(), residual).ok());
        assert(match(8300).restored_ckpt_tokens == 0);
        fill(0x11);
        assert(
            cache.insert_turn_checkpoint(*backend, prompt.first(261), ring, kv.value(), residual, index, 42)
                .ok());
        index.reset();
        fill(0x22);
        assert(cache.insert_turn_checkpoint(*backend, prompt.first(512), ring, kv.value(), residual).ok());
        fill(0x33);
        assert(cache.insert_turn_checkpoint(*backend, prompt.first(4096), ring, kv.value(), residual).ok());
        assert(cache.stats().l1_checkpoints == 1 && cache.stats().l2_pinned_bytes == 4096 &&
               cache.stats().l3_bytes == 4096);

        fill(0xff);
        auto hit = match(270);
        assert(hit.restored_ckpt_tokens == 261 && hit.matched_kv_tokens == 261);
        assert(hit.restored_anchor_token == 42 && hit.restored_ple_prev2[0] == tokens[259] &&
               hit.restored_ple_prev2[1] == tokens[260]);
        verify(0x11);
        assert(index.snapshot().value() == saved_index.value());
        assert(cache.stats().io_uring_transfers + cache.stats().direct_fallback_transfers == 2);
        assert(match(600).restored_ckpt_tokens == 512);
        verify(0x22);
        assert(index.committed_tokens() == 0);
        assert(match(8300).restored_ckpt_tokens == 4096);
        verify(0x33);

        // A divergent block cannot match any of the later identical blocks.
        tokens[1025] ^= 1;
        hit = match(8300);
        assert(hit.matched_kv_tokens == 1024 && hit.restored_ckpt_tokens == 512);
        tokens[1025] ^= 1;
        tokens[250] ^= 1;
        assert(match(8300).matched_kv_tokens == 0);
        assert(cache.restored_anchor_wide_residual_bf16().empty());
        tokens[250] ^= 1;

        // Push the original turn beyond the one-page NVMe quota.
        fill(0x44);
        assert(cache.insert_turn_checkpoint(*backend, prompt.first(8192), ring, kv.value(), residual).ok());
        assert(match(270).restored_ckpt_tokens == 0);
        assert(match(600).restored_ckpt_tokens == 512);
        verify(0x22);
        assert(cache.stats().l3_bytes == 4096);
        auto bad = cache.match_and_restore(*backend, prompt, ring, index, {}, {});
        assert(!bad.ok() && bad.error().code == ErrCode::ModelMismatch);
    }
    assert(backend->query_mem_info().value().used_bytes == baseline);

    // Disk-only checkpoints test direct writes, partial-block branches and replacement.
    cfg.l1_dnpu_max_checkpoints = cfg.l2_host_pinned_bytes = 0;
    cfg.l3_nvme_quota_bytes = 8192;
    auto disk = HybridRadixCache::create(*backend, cfg);
    assert(disk.ok());
    for (int id : {35, 36, 36}) {
        tokens[0] = id;
        assert(disk.value().insert_turn_checkpoint(*backend, prompt.first(1), ring, {}, {}).ok());
    }
    auto hit = disk.value().match_and_restore(*backend, prompt, ring, index, {}, {});
    assert(hit.ok() && hit.value().restored_anchor_token == 36 &&
           hit.value().restored_ple_prev2[0] == 248044);
    tokens[0] = 35;
    hit = disk.value().match_and_restore(*backend, prompt, ring, index, {}, {});
    assert(hit.ok() && hit.value().restored_anchor_token == 35);
    std::vector<uint16_t> too_large(4097);
    auto oversized = disk.value().insert_turn_checkpoint(*backend, prompt, ring, {}, too_large);
    assert(!oversized.ok() && oversized.error().code == ErrCode::OutOfMemory);
    assert(std::filesystem::is_empty(directory));
    assert(std::filesystem::remove(directory));
    assert(backend->free_buffer(kv.value()).ok());
    std::printf("L3 O_DIRECT transactions via io_uring %zu, synchronous fallback %zu\n",
                disk.value().stats().io_uring_transfers, disk.value().stats().direct_fallback_transfers);
}
