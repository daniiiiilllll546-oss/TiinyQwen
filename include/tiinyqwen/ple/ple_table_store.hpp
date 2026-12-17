#pragma once
#include "tiinyqwen/core/status.hpp"

namespace tiinyqwen {

struct PleConfig {
    uint64_t seed{1234};
    uint32_t ple_dense_layer_id{0};
    uint32_t vocab_size{248320};
    uint64_t ngram_vocab_size_base{10000000};
    uint32_t pad_multiple{512};
    uint32_t num_heads{16};
    uint32_t head_dim{128};
    uint32_t num_shards{128};
    int32_t eos_token_id{248044};
    int32_t image_token_id{248056};
    int32_t video_token_id{248057};
    DType storage_dtype{DType::IQ4_NL};
    size_t lru_cache_rows{262144};
    bool use_direct_io{true};
    bool use_mmap{false}; // Read-only, immutable shards. Bypasses LRU and direct I/O.
    bool prefault{false}; // Touch all mapped pages at open, subject to available RAM.
    bool prefer_uring{true};
};

class PleTableStore {
  public:
    // GGML Q4_0, one FP16 scale followed by 16 packed bytes per 32 values.
    static Result<void> encode_q4(std::span<const float>, std::span<uint8_t>);
    // Raw, row-major table or a directory of equally sized contiguous shards.
    // File names in a directory sort in shard order (e.g. 000.bin ... 127.bin).
    // IQ4_NL stores one little-endian FP16 scale and 16 bytes per 32 values.
    static Result<PleTableStore> open(std::string_view shard_path_or_dir, const PleConfig &cfg);
    // Construct the hash index without requiring the embedding weights.
    static Result<PleTableStore> create_index(const PleConfig &cfg);
    [[nodiscard]] static std::array<uint64_t, 3>
    derive_splitmix64_multipliers(uint64_t seed, uint32_t ple_dense_layer_id, uint32_t vocab_size) noexcept;
    [[nodiscard]] static std::array<uint64_t, 16> compute_head_primes(uint64_t base) noexcept;
    [[nodiscard]] uint64_t padded_total_rows() const noexcept { return padded_total_rows_; }

    void compute_token_rows(int32_t tok_curr, int32_t tok_prev1, int32_t tok_prev2,
                            std::span<uint64_t, 16> out_global_rows) const noexcept;
    // prev_2_tokens is chronological. Output has shape [B,16,head_dim].
    Result<void> gather_batch_fp16(std::span<const int32_t> tokens, std::array<int32_t, 2> prev_2_tokens,
                                   std::span<uint16_t> out_fp16_embeddings);

  private:
    PleTableStore() = default;
    PleConfig cfg_{};
    std::array<uint64_t, 3> mul_{};
    std::array<uint64_t, 16> primes_{};
    std::array<uint64_t, 16> offsets_{};
    uint64_t padded_total_rows_{0};
    struct Storage;
    std::shared_ptr<Storage> storage_;
};

// Four depthwise slices on [1,9+B,4,H]. Weights are tap-major, oldest first.
// Output includes the highway scale when folded. commit_tokens can be zero
// during verification, or any accepted prefix (defaults to all B positions).
Result<void> ple_conv4_silu(std::span<float> history_9x4xH, std::span<const float> current_Bx4xH,
                            std::span<const float> taps_4x4xH, uint32_t B, std::span<float> output_Bx4xH,
                            bool folded = true, uint32_t commit_tokens = UINT32_MAX);

} // namespace tiinyqwen
