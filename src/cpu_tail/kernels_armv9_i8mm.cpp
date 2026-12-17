#include "tiinyqwen/cpu_tail/quant_blocks.hpp"
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace tiinyqwen {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
namespace {
// Rows of A are consecutive weight rows. B is column-major, one
// activation per 8-byte column. SMMLA returns [r0b0,r0b1,r1b0,r1b1].
inline int8x16_t pair(const block_q8_0_s64 &a, const block_q8_0_s64 &b, int k) {
  return vcombine_s8(vld1_s8(a.qy + k), vld1_s8(b.qy + k));
}
template <int K>
inline int32x4_t singles(int8x16_t const (&w)[K], const int8_t *y) {
  auto s = vdupq_n_s32(0);
  for (int k = 0; k < K; ++k) {
    auto v = vld1_s8(y + 8 * k);
    s = vdotq_s32(s, w[k], vcombine_s8(v, v));
  }
  return vpaddq_s32(s, s);
}
} // namespace
#elif defined(__AVX2__)
namespace {
inline __m128i load_pair(const uint8_t *a, const uint8_t *b) {
  return _mm_unpacklo_epi64(_mm_loadu_si64(a), _mm_loadu_si64(b));
}
inline __m256i concat(__m128i a, __m128i b) {
  return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
}
inline __m256i products(__m256i w, const int8_t *y) {
  // Pairwise sums are bounded by 2*15*128, so VPMADDUBSW is exact.
  return _mm256_maddubs_epi16(
      w, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y)));
}
inline int32_t reduce(__m256i pairs) {
  auto partial = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
  auto sum = _mm_add_epi32(_mm256_castsi256_si128(partial),
                           _mm256_extracti128_si256(partial, 1));
  sum = _mm_hadd_epi32(sum, sum);
  return _mm_cvtsi128_si32(_mm_hadd_epi32(sum, sum));
}
} // namespace
#endif

void dot_q2(const block_q2_0x2_arm &x, std::span<const block_q8_0_s64> in,
            std::span<Dot2> out) noexcept {
  if (in.size() > out.size())
    return;
  size_t b = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
  int8x16_t w[8];
  const auto mask = vdupq_n_u8(3);
  for (int k = 0; k < 8; k += 4) {
    auto a = vld1q_u8(x.qs + 4 * k);
    w[k] = vreinterpretq_s8_u8(vandq_u8(a, mask));
    w[k + 1] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(a, 2), mask));
    w[k + 2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(a, 4), mask));
    w[k + 3] = vreinterpretq_s8_u8(vshrq_n_u8(a, 6));
  }
  for (; b + 1 < in.size(); b += 2) {
    int32x2_t c = {-in[b].sum_qy, -in[b + 1].sum_qy};
    auto s = vcombine_s32(c, c);
    for (int k = 0; k < 8; ++k)
      s = vmmlaq_s32(s, w[k], pair(in[b], in[b + 1], k * 8));
    auto t = vtrn_s32(vget_low_s32(s), vget_high_s32(s));
    vst1_s32(out[b].data(), t.val[0]);
    vst1_s32(out[b + 1].data(), t.val[1]);
  }
  if (b < in.size()) {
    auto s = vget_low_s32(singles(w, in[b].qy));
    vst1_s32(out[b].data(), vsub_s32(s, vdup_n_s32(in[b].sum_qy)));
  }
#elif defined(__AVX2__)
  for (int r = 0; r < 2; ++r) {
    auto a = load_pair(x.qs + 8 * r, x.qs + 8 * r + 16);
    auto mask = _mm_set1_epi8(3);
    auto p0 = _mm_and_si128(a, mask);
    auto p1 = _mm_and_si128(_mm_srli_epi16(a, 2), mask);
    auto p2 = _mm_and_si128(_mm_srli_epi16(a, 4), mask);
    auto p3 = _mm_and_si128(_mm_srli_epi16(a, 6), mask);
    auto lo = concat(_mm_unpacklo_epi64(p0, p1), _mm_unpacklo_epi64(p2, p3));
    auto hi = concat(_mm_unpackhi_epi64(p0, p1), _mm_unpackhi_epi64(p2, p3));
    for (b = 0; b < in.size(); ++b) {
      const auto *y = in[b].qy;
      out[b][r] =
          reduce(_mm256_add_epi16(products(lo, y), products(hi, y + 32))) -
          in[b].sum_qy;
    }
  }
#else
  for (; b < in.size(); ++b)
    out[b] = dot_q2_ref(x, in[b]);
#endif
}

void dot_q4(const block_q4_0x4_arm &x, std::span<const block_q8_0_s64> in,
            std::span<Dot4> out, bool upper) noexcept {
  if (in.size() > out.size())
    return;
  size_t b = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
  const int offset = upper * 32;
  int8x16_t w[2][4];
  for (int r = 0; r < 2; ++r)
    for (int k = 0; k < 2; ++k) {
      const auto a = vld1q_u8(x.qs + 16 * r + 32 * k);
      const auto bias = vdupq_n_s8(8);
      w[r][k] =
          vsubq_s8(vreinterpretq_s8_u8(vandq_u8(a, vdupq_n_u8(15))), bias);
      w[r][k + 2] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(a, 4)), bias);
    }
  for (; b + 1 < in.size(); b += 2) {
    auto a = vdupq_n_s32(0), c = vdupq_n_s32(0);
    for (int k = 0; k < 4; ++k) {
      auto v = pair(in[b], in[b + 1], offset + 8 * k);
      a = vmmlaq_s32(a, w[0][k], v);
      c = vmmlaq_s32(c, w[1][k], v);
    }
    auto t = vuzpq_s32(a, c);
    vst1q_s32(out[b].data(), t.val[0]);
    vst1q_s32(out[b + 1].data(), t.val[1]);
  }
  if (b < in.size()) {
    auto a = vget_low_s32(singles(w[0], in[b].qy + offset));
    auto c = vget_low_s32(singles(w[1], in[b].qy + offset));
    vst1q_s32(out[b].data(), vcombine_s32(a, c));
  }
#elif defined(__AVX2__)
  for (int r = 0; r < 4; ++r) {
    auto packed = load_pair(x.qs + 8 * r, x.qs + 8 * r + 32);
    auto both = concat(packed, _mm_srli_epi16(packed, 4));
    auto nibbles = _mm256_and_si256(both, _mm256_set1_epi8(15));
    for (b = 0; b < in.size(); ++b) {
      const auto *y = in[b].qy + 32 * upper;
      auto bias = products(_mm256_set1_epi8(8), y);
      out[b][r] = reduce(_mm256_sub_epi16(products(nibbles, y), bias));
    }
  }
#else
  for (; b < in.size(); ++b)
    out[b] = dot_q4_ref(x, in[b], upper);
#endif
}
} // namespace tiinyqwen
