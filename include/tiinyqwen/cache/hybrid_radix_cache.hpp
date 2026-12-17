#pragma once
#include "tiinyqwen/qsa/index_share_qsa_indexer.hpp"
#include "tiinyqwen/state/gdn_rollback_ring.hpp"

namespace tiinyqwen {

struct RadixCacheConfig {
    static constexpr uint32_t kBlockTokens = 256;
    static constexpr uint32_t kCheckpointIntervalTokens = 4096;
    static constexpr size_t kOdirectAlign = 4096;
    size_t l1_dnpu_max_checkpoints{4};
    size_t l2_host_pinned_bytes{8ULL * 1024 * 1024 * 1024};
    size_t l3_nvme_quota_bytes{128ULL * 1024 * 1024 * 1024};
    std::string l3_nvme_dir{"/data/tiinyqwen/radix"};
};

struct PrefixMatchResult {
    // Shared full blocks can extend beyond the last recoverable recurrent state.
    // Resume execution at restored_ckpt_tokens even on a longer KV match.
    uint32_t matched_kv_tokens{0};
    uint32_t restored_ckpt_tokens{0};
    int32_t restored_anchor_token{248044};
    std::array<int32_t, 2> restored_ple_prev2{248044, 248044};
};

struct RadixCacheStats {
    size_t l1_checkpoints{}, l2_pinned_bytes{}, l3_bytes{};
    size_t io_uring_transfers{}, direct_fallback_transfers{};
};

// One generation session per cache. The backend must outlive the cache.
// Insert at each checkpoint boundary and at the end of a turn. Partial final
// blocks are indexed separately so that continuation prompts can reuse them.
class HybridRadixCache {
  public:
    static Result<HybridRadixCache> create(DeviceBackend &backend, const RadixCacheConfig &cfg);
    HybridRadixCache(HybridRadixCache &&) noexcept;
    HybridRadixCache &operator=(HybridRadixCache &&) noexcept;
    ~HybridRadixCache();
    Result<PrefixMatchResult> match_and_restore(DeviceBackend &backend,
                                                std::span<const int32_t> prompt_tokens,
                                                GdnRollbackRing &gdn_ring, IndexShareQsaIndexer &qsa_indexer,
                                                BufferHandle dflash2_kv_dev_buf, StreamHandle stream);
    Result<void> insert_turn_checkpoint(DeviceBackend &backend, std::span<const int32_t> full_tokens,
                                        const GdnRollbackRing &gdn_ring, BufferHandle dflash2_kv_dev_buf,
                                        std::span<const uint16_t> anchor_wide_residual_bf16);
    Result<void> insert_turn_checkpoint(DeviceBackend &backend, std::span<const int32_t> full_tokens,
                                        const GdnRollbackRing &gdn_ring, BufferHandle dflash2_kv_dev_buf,
                                        std::span<const uint16_t> anchor_wide_residual_bf16,
                                        const IndexShareQsaIndexer &qsa_indexer, int32_t next_anchor = -1);

    [[nodiscard]] std::span<const uint16_t> restored_anchor_wide_residual_bf16() const noexcept;
    [[nodiscard]] RadixCacheStats stats() const noexcept;

  private:
    struct Impl;
    explicit HybridRadixCache(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace tiinyqwen
