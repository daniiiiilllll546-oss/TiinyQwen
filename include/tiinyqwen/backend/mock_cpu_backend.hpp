#pragma once
#include "tiinyqwen/backend/device_backend.hpp"

namespace tiinyqwen {
// Mock modules use "mock:verify" for state passthrough or a JSON checkpoint
// with kind "rnn", vocab V, hidden H, and row-major FP32 arrays embedding[V,H],
// recurrent[H,H] and lm_head[V,H]. Bind exactly B int32 tokens (1 <= B <= 8).
// The first H floats of state_in are the recurrent state. step i writes
// state_out_{i+1} and logits[i,:]. Padding in each state is carried forward.

// Reduced HC branch for parity testing. Let a = fold ? 1/16 : 1, R = a*residual,
// n = grouped_offset_rmsnorm(R, weights, 1e-6*a*a).
// down[j] = sum_s n[s,j]*w_down[s]/4
// out[s,j] = R[s,j] + (a*branch[j])*down[j]*w_inject[s]/4 + a*SiLU(ple_conv[s,j])
// round_fp16 rounds the stored R and out only. Accumulation is always FP32.
Result<void> mock_hc_forward(std::span<const float> residual_4h, std::span<const float> weights_h,
                             std::span<const float> w_down_4, std::span<const float> w_inject_4,
                             std::span<const float> branch_h, std::span<const float> ple_conv_4h,
                             std::span<float> out_4h, bool fold = true, bool round_fp16 = false);
} // namespace tiinyqwen
