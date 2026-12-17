#pragma once
#include "tiinyqwen/core/status.hpp"

namespace tiinyqwen {

struct DrafterConfig {
    std::string arch{"DFlash2DraftModel"};
    uint32_t block_size{8};
    int32_t mask_token_id{248077};
    uint32_t selector_rank{256};
    uint32_t selector_top_k{16};
    uint32_t conv_kernel_size{2};
    uint32_t conv_group_size{16};
    uint32_t sliding_window{2048};
    std::array<uint32_t, 5> target_layer_ids{19, 23, 27, 31, 35};
    bool tap_four_stream_mean{false};
};

Result<DrafterConfig> load_drafter_config(std::string_view path);

class CandidateSelector {
  public:
    // Copies the two [vocab_size, rank] codebooks. Selection has no allocations.
    static Result<CandidateSelector> create(std::span<const uint16_t> pred_bf16,
                                            std::span<const uint16_t> succ_bf16,
                                            uint32_t vocab_size = 248320, uint32_t rank = 256);

    // Score p -> c at t = unary[t,c] + dot(pred[p] * gate[t], succ[c]).
    // Writes seven drafts (anchor excluded). False selects the local greedy walk.
    // Malformed shapes or token ids leave the destination untouched.
    void select_path(int32_t anchor_token_id, std::span<const int32_t> top16_ids_7x16,
                     std::span<const float> top16_unary_logits_7x16,
                     std::span<const uint16_t> gates_fp16_7x256,
                     std::span<int32_t> out_draft_tokens, bool use_viterbi = true) const noexcept;

  private:
    struct Codebooks;
    std::shared_ptr<const Codebooks> tables_;
};

} // namespace tiinyqwen
