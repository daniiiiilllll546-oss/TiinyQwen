#pragma once
#include "tiinyqwen/ple/ple_table_store.hpp"
#include "tiinyqwen/qsa/index_share_qsa_indexer.hpp"
#include "tiinyqwen/state/gdn_rollback_ring.hpp"
#include <optional>

namespace tiinyqwen {
// All three text targets use the 248044 Qwen mergeable byte ranks.
// Supply NFC text for checkpoints that require normalization. User content
// always uses ordinary tokens, including strings that spell control tokens.
class QwenTokenizer {
  public:
    static Result<QwenTokenizer> load(std::string_view tiktoken_model);
    Result<std::vector<int32_t>> encode(std::string_view utf8) const;
    Result<std::vector<int32_t>> chat(std::string_view user, bool thinking) const;
    Result<std::string_view> decode(int32_t id) const;

  private:
    struct Vocabulary;
    std::shared_ptr<Vocabulary> vocab_;
};
enum class Gate { Sigmoid, Swish };
struct ModelConfig {
    std::string type;
    uint32_t layers{}, dnpu_layers{}, hidden_size{}, streams{}, hc_rank{}, experts{}, top_k{}, intermediate{};
    Gate gate{};
    GdnRingConfig ring;
    std::optional<PleConfig> ple;
    std::optional<QsaIndexerConfig> qsa;
    bool full_attention(uint32_t layer) const { return layer % 4 == 3; }
    static Result<ModelConfig> for_type(std::string_view type);
    static Result<ModelConfig> load(std::string_view config_json_path);
};
constexpr float eps_fold = 1e-6f / 256;
Result<void> rmsnorm(std::span<const float> x, std::span<const float> weights, std::span<float> out,
                     float eps = 1e-6f);
Result<void> offset_rmsnorm(std::span<const float> x, std::span<const float> weights, std::span<float> out,
                            float eps = 1e-6f);
Result<void> grouped_offset_rmsnorm(std::span<const float> x, std::span<const float> weights,
                                    std::span<float> out, float eps = 1e-6f);
Result<void> gated_norm(std::span<const float> x, std::span<const float> z, std::span<const float> weights,
                        Gate gate, std::span<float> out, float eps = 1e-6f);
} // namespace tiinyqwen
