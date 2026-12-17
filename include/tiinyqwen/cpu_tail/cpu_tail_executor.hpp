#pragma once
#include "tiinyqwen/cpu_tail/quant_blocks.hpp"
namespace tiinyqwen {
// One tail per sequence. Weights are a read-only mapping of the repacker
// output.
class CpuTailExecutor {
public:
  CpuTailExecutor() = default;
  CpuTailExecutor(CpuTailExecutor &&) noexcept = default;
  CpuTailExecutor &operator=(CpuTailExecutor &&) noexcept = default;
  static Result<CpuTailExecutor> open(std::string_view packed_path);
  // Inputs and taps are in the folded (1/16) domain. Taps are [B,2,2560].
  Result<void>
  forward_tail_block(std::span<const uint16_t> r_alpha_in_fp16_Bx10240,
                     uint32_t base_pos, uint32_t B,
                     std::span<uint16_t> out_final_norm_fp16_Bx2560,
                     std::span<uint16_t> out_dflash_taps_L35_L45_fp16);
  void commit_tail_gdn_ring(uint32_t accepted_drafts) noexcept;

private:
  struct State;
  std::shared_ptr<State> state_;
};
} // namespace tiinyqwen
