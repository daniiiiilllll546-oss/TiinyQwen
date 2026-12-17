#pragma once
#include "tiinyqwen/cache/hybrid_radix_cache.hpp"
#include "tiinyqwen/ple/ple_table_store.hpp"
#include "tiinyqwen/qsa/index_share_qsa_indexer.hpp"
#include "tiinyqwen/spec/candidate_selector.hpp"
#include "tiinyqwen/state/gdn_rollback_ring.hpp"
#include <functional>
#include <random>
#include <charconv>
#include <cmath>

namespace tiinyqwen {
class CpuTailExecutor;
struct VerifyPolicy {
 bool fly=false;
 float tau=.05f;
 std::function<unsigned()> waiting;
 bool option(std::string_view flag,std::string_view value){
  if(flag=="--verify-mode" && (value=="fly"||value=="greedy")){fly=value=="fly";return true;}
  if(flag!="--fly-tau") return false;
  auto end=value.data()+value.size();
  auto [p,e]=std::from_chars(value.data(),end,tau);
  return p==end && e==std::errc{} && std::isfinite(tau) && tau>=0;
 }
};
struct AdaptiveWidth {
 unsigned width=8;
 float ema=1, length=8;
 unsigned probes=0;
 void observe(unsigned attempted,unsigned accepted,unsigned waiting){
   length+=.2f*(accepted-length);
   if(attempted>1)ema+=.2f*(float(accepted-1)/(attempted-1)-ema);
   if(waiting>=3 || (width>1 && ema<.35f)){
      width=width==8?4:1; probes=0;
   }else if(!waiting && width==1 && ++probes>=4){
      // A one-token step provides no acceptance evidence. Probe at four.
      width=4;ema=.5f;probes=0;
   }else if(!waiting && width==4 && ema>.7f)width=8;
 }
};
using TokenSink=std::function<bool(int32_t,std::string_view)>;
struct StepStats {
    uint32_t verify_width{8}, accepted_tokens{1};
    double draft_ms{}, qsa_scan_ms{}, selector_us{}, delta_dma_ms{}, verify_ms{};
};
// The caller owns the session resources. All committed state precedes the
// unconsumed anchor. A successful step appends the anchor and accepted drafts.
struct LoopBindings {
    VerifyPolicy policy; bool adaptive=false;
    DeviceBackend *backend{};
    GdnRollbackRing *ring{};
    ModuleHandle verify{}, drafter{}, lm_head{};
    // Optional cache for a single model and session KV archive. Tail checkpoints
    // require additional CPU state and cannot use device-only checkpoints.
    HybridRadixCache *cache{};
    BufferHandle draft_kv{};
    uint32_t tap_width{}; // hidden width of each of the five drafter inputs
    StreamHandle stream{};
    uint32_t width{8}, vocab{248320};
    int32_t eos{248044};
    DrafterConfig draft_config;
    const CandidateSelector *selector{};
    PleTableStore *ple{};
    uint32_t ple_dim{128};
    CpuTailExecutor *tail{};
    IndexShareQsaIndexer *qsa{};
    QsaIndexerConfig qsa_config;
    // A fixed-width graph is causal. Pad its unused suffix and never commit it.
    uint32_t fixed_width{};
    // KV update layout [attention_layer, B, packed_row_bytes]. Dense attention
    // addresses all positions directly. QSA uses a 512-token circular suffix.
    size_t kv_row_bytes{};
    std::vector<BufferHandle> hot_kv, kv_archive;
    // Optional alternative drafter and verifier for host models. A verifier writes
    // logits [B,V], raw keys [B,L,D], queries [B,L,H,D], packed KV [L,B,row] and ring steps 1..B.
    std::function<Result<void>(int32_t, std::span<const int32_t>, std::span<int32_t>)> propose;
    std::function<Result<void>(uint32_t, std::span<const int32_t>, std::span<float>, std::span<uint16_t>,
                               std::span<uint16_t>, std::span<std::byte>)>
        evaluate;
};
class SpeculativeLoop {
  public:
    explicit SpeculativeLoop(LoopBindings bindings = {}, uint64_t seed = 1234);
    Result<StepStats> step_greedy_or_sampled(int32_t &inout_anchor_token,
                                             std::vector<int32_t> &committed_history, float temperature = 0,
                                             float top_p = 0.95f, uint32_t top_k = 20);
    // Teacher-forced prefix. Does not consume the last (anchor) token of a prompt.
    Result<void> prefill(std::span<const int32_t> prefix, std::vector<int32_t> &committed_history);
    Result<void> checkpoint(std::span<const int32_t> history, int32_t next_anchor);
    Result<PrefixMatchResult> restore_prefix(std::span<const int32_t> prompt, std::vector<int32_t> &history);
    void set_width(uint32_t width) { b_.width = width; }
    std::span<const uint16_t> committed_taps() const { return taps_; }

  private:
    LoopBindings b_;
    AdaptiveWidth controller_;
    std::mt19937_64 random_;
    std::vector<uint16_t> taps_, queries_, keys_, pending_taps_, pending_queries_;
    std::vector<float> logits_;
    std::vector<std::byte> kv_updates_;
    std::vector<int32_t> block_ids_;
    size_t staged_width_{};
    Result<void> publish_kv(size_t pos, size_t count, bool restoring = false);
    Result<void> draft(int32_t, std::span<const int32_t>, std::span<int32_t>, StepStats &);
    Result<void> verify(std::span<const int32_t>, std::span<const int32_t>, StepStats &);
    Result<void> commit(std::span<const int32_t>, std::vector<int32_t> &);
    Result<int32_t> sample(std::span<const float>, float, float, uint32_t);
};
struct SessionUsage {
    uint32_t prompt_tokens{}, generated_tokens{};
    bool hit_limit{};
};
// A manifest names one fixed-width XH2 graph set and its local sidecars.
// Emits decoded text as a byte stream, preserving split UTF-8 tokens.
Result<void> run_qwen_session(std::string_view manifest, std::string_view prompt, uint32_t max_tokens,
                              float temperature, float top_p, uint32_t top_k,
                              const std::function<bool(char)> &emit, uint32_t width = 8, bool thinking = true,
                              SessionUsage *usage = nullptr, uint32_t thinking_limit = UINT32_MAX, VerifyPolicy policy={}, TokenSink tokens_out={});
// Run a byte-vocabulary JSON RNN on the mock backend. Outputs one token at a time.
// The callback can stop generation, including on client disconnect.
Result<void> run_byte_model(std::string_view checkpoint, std::string_view prompt, uint32_t max_tokens,
                            float temperature, float top_p, uint32_t top_k,
                            const std::function<bool(char)> &emit, uint32_t width = 8, VerifyPolicy policy={});
} // namespace tiinyqwen
