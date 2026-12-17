#pragma once
#include "tiinyqwen/backend/device_backend.hpp"

namespace tiinyqwen {

// Four-head ranking score. Keys use the same 2^-8 scaling as the hardware path.
float qsa_score(std::span<const uint8_t> key, std::span<const uint16_t> query);

struct QsaIndexerConfig {
    uint32_t num_qsa_layers{10};
    uint32_t dnpu_qsa_layers{10};
    uint32_t num_q_heads{4};
    uint32_t head_dim{128};
    uint32_t rotary_dim{64};
    uint32_t compress_ratio{4};
    uint32_t block_budget{512};
    uint32_t local_ring_tokens{504};
    uint32_t max_context_tokens{262144};
    static constexpr uint32_t kPendingRawRingSlots = 16;
    static constexpr uint32_t kHotWindowTokens = 2560;
};

struct DeltaDmaOp {
    uint32_t qsa_layer_idx;
    uint32_t hot_slot_block_idx;
    uint32_t global_block_id;
};

class IndexShareQsaIndexer {
public:
    // Pooled FP8 keys [complete blocks,2,256], query [16,256].
    static Result<std::vector<uint32_t>> qwen4_positions(std::span<const uint8_t>,std::span<const uint16_t>,uint32_t tokens);
public:
    // The backend owns the pinned arena and must outlive the indexer.
    static Result<IndexShareQsaIndexer> create(DeviceBackend& backend, const QsaIndexerConfig& cfg);
    IndexShareQsaIndexer(IndexShareQsaIndexer&&) noexcept;
    IndexShareQsaIndexer& operator=(IndexShareQsaIndexer&&) noexcept;
    ~IndexShareQsaIndexer();

    // Offset RMSNorm parameters [layers, dim], shared across heads. Defaults to zero.
    Result<void> set_norm_weights(std::span<const float> q, std::span<const float> k);

    // Raw projected keys [B, layers, dim], queries [layers, heads, dim].
    // The last committed query is at next_anchor_pos - 1.
    void stage_verify_raw_keys(std::span<const uint16_t> qsa_indexer_out_fp16,
                               uint32_t base_pos, uint32_t B);
    // accepted_count includes the anchor. Rejected keys are never pooled.
    void commit_accepted_keys(uint32_t base_pos, uint32_t accepted_count);
    Result<void> status() const;
    Result<std::vector<DeltaDmaOp>> run_lookahead_scan_8x_a720(
        std::span<const uint16_t> committed_anchor_q_raw_fp16, uint32_t next_anchor_pos);

    // Non-owning pinned host archives in [layer][global block][KV bytes]
    // order. The first block_budget blocks of each device buffer are hot slots.
    Result<void> bind_kv_archive(std::span<const BufferHandle> host_buffers, size_t block_bytes);
    Result<void> admit_delta_dma(DeviceBackend& backend, std::span<const DeltaDmaOp> ops,
                                 std::span<const BufferHandle> dnpu_kv_buffers, StreamHandle dma_stream);
    std::span<const uint8_t> pooled_keys(uint32_t layer) const noexcept;
    std::span<const uint32_t> selected_blocks(uint32_t layer) const noexcept;
    uint32_t committed_tokens() const noexcept;

    // Checkpoints contain committed keys, including the incomplete last pool.
    // KV archives are independent. Residency is invalidated on restore.
    Result<std::vector<std::byte>> snapshot() const;
    Result<void> restore(std::span<const std::byte>);
    void reset() noexcept;

private:
    struct State;
    IndexShareQsaIndexer();
    std::unique_ptr<State> state_;
};

} // namespace tiinyqwen
