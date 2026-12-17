#include "tiinyqwen/cpu_tail/quant_blocks.hpp"
#include <algorithm>
#include <cmath>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace tiinyqwen {
block_q2_0x2_arm pack_q2(std::span<const block_q2_0_ggml, 2> rows) noexcept {
  block_q2_0x2_arm out{rows[0].d, rows[1].d, {}};
  for (int r = 0; r < 2; ++r)
    for (int j = 0; j < 64; ++j) {
      const auto v = (rows[r].qs[j / 4] >> (2 * (j % 4))) & 3;
      out.qs[(j / 32) * 16 + 8 * r + j % 8] |= v << (2 * ((j / 8) % 4));
    }
  return out;
}

block_q4_0x4_arm pack_q4(std::span<const block_q4_0_ggml, 4> rows) noexcept {
  block_q4_0x4_arm out{};
  for (int r = 0; r < 4; ++r) {
    out.d[r] = rows[r].d;
    for (int j = 0; j < 16; ++j)
      out.qs[(j / 8) * 32 + 8 * r + j % 8] = rows[r].qs[j];
  }
  return out;
}

block_q8_0_s64 quantize_q8(std::span<const float, 64> x) noexcept {
  block_q8_0_s64 out{};
  float a = 0;
  for (float v : x)
    a = std::max(a, std::abs(v));
  out.d_y = a / 127;
  if (out.d_y > 0 && std::isfinite(out.d_y)) {
#if defined(__SSE2__)
    // Reproduce std::round (ties away from zero) without rounding the
    // sum of |x| + .5 up to the wrong integer near a half-way boundary.
    auto scale = _mm_set1_ps(out.d_y);
    auto sum = _mm_setzero_si128();
    for (unsigned i = 0; i < 64; i += 16) {
      __m128i q[4];
      for (unsigned j = 0; j < 4; ++j) {
        auto y = _mm_div_ps(_mm_loadu_ps(x.data() + i + j * 4), scale);
        auto sign = _mm_srai_epi32(_mm_castps_si128(y), 31);
        auto abs = _mm_min_ps(_mm_andnot_ps(_mm_set1_ps(-0.f), y), _mm_set1_ps(127.f));
        auto integer = _mm_cvttps_epi32(abs);
        auto fraction = _mm_sub_ps(abs, _mm_cvtepi32_ps(integer));
        auto rounded = _mm_sub_epi32(
            integer, _mm_castps_si128(_mm_cmpge_ps(fraction, _mm_set1_ps(.5f))));
        q[j] = _mm_sub_epi32(_mm_xor_si128(rounded, sign), sign);
        sum = _mm_add_epi32(sum, q[j]);
      }
      auto bytes =
          _mm_packs_epi16(_mm_packs_epi32(q[0], q[1]), _mm_packs_epi32(q[2], q[3]));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(out.qy + i), bytes);
    }
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    out.sum_qy = _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_srli_si128(sum, 4)));
#else
    for (int j = 0; j < 64; ++j) {
      out.qy[j] =
          static_cast<int8_t>(std::clamp(std::round(x[j] / out.d_y), -127.f, 127.f));
      out.sum_qy += out.qy[j];
    }
#endif
  }
  return out;
}

Dot2 dot_q2_ref(const block_q2_0x2_arm &w, const block_q8_0_s64 &y) noexcept {
  Dot2 out{-y.sum_qy, -y.sum_qy};
  for (int r = 0; r < 2; ++r)
    for (int j = 0; j < 64; ++j)
      out[r] +=
          ((w.qs[16 * (j / 32) + 8 * r + j % 8] >> (2 * ((j / 8) % 4))) & 3) * y.qy[j];
  return out;
}

Dot4 dot_q4_ref(const block_q4_0x4_arm &w, const block_q8_0_s64 &y, bool upper) noexcept {
  Dot4 out{};
  for (int r = 0; r < 4; ++r)
    for (int j = 0; j < 32; ++j)
      out[r] +=
          (((w.qs[32 * ((j / 8) % 2) + 8 * r + j % 8] >> (4 * (j / 16))) & 15) - 8) *
          y.qy[j + upper * 32];
  return out;
}
} // namespace tiinyqwen
