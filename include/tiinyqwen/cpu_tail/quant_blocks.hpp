#pragma once
#include "tiinyqwen/core/types.hpp"

namespace tiinyqwen {
#pragma pack(push, 1)
struct block_q2_0_ggml {
  uint16_t d;
  uint8_t qs[16];
};
struct block_q4_0_ggml {
  uint16_t d;
  uint8_t qs[16];
};
// Each 16-byte vector contains two contiguous 8-column row slices.
// Q2 packs columns 8 apart in successive bit planes, Q4 packs 16 apart.
struct alignas(2) block_q2_0x2_arm {
  uint16_t d0, d1;
  uint8_t qs[32];
};
struct alignas(2) block_q4_0x4_arm {
  uint16_t d[4];
  uint8_t qs[64];
};
#pragma pack(pop)
static_assert(sizeof(block_q2_0_ggml) == 18 && sizeof(block_q4_0_ggml) == 18);
static_assert(sizeof(block_q2_0x2_arm) == 36 && sizeof(block_q4_0x4_arm) == 72);
struct alignas(16) block_q8_0_s64 {
  float d_y;
  int32_t sum_qy;
  int8_t qy[64];
};

block_q2_0x2_arm pack_q2(std::span<const block_q2_0_ggml, 2> rows) noexcept;
block_q4_0x4_arm pack_q4(std::span<const block_q4_0_ggml, 4> rows) noexcept;
block_q8_0_s64 quantize_q8(std::span<const float, 64> x) noexcept;
using Dot2 = std::array<int32_t, 2>;
using Dot4 = std::array<int32_t, 4>;
Dot2 dot_q2_ref(const block_q2_0x2_arm &, const block_q8_0_s64 &) noexcept;
Dot4 dot_q4_ref(const block_q4_0x4_arm &, const block_q8_0_s64 &,
                bool upper_half = false) noexcept;
// B outputs, one per activation. The Q4 kernel uses either half of the same Q8
// block.
void dot_q2(const block_q2_0x2_arm &, std::span<const block_q8_0_s64>,
            std::span<Dot2>) noexcept;
void dot_q4(const block_q4_0x4_arm &, std::span<const block_q8_0_s64>,
            std::span<Dot4>, bool upper_half = false) noexcept;
} // namespace tiinyqwen
