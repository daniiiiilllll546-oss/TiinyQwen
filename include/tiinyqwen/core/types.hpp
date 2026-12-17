#pragma once
#include "tiinyqwen/core/status.hpp"
#include <bit>
namespace tiinyqwen {
inline float from_bf16(uint16_t bits) noexcept { return std::bit_cast<float>(uint32_t(bits) << 16); }
inline uint16_t to_bf16(float f) noexcept {
    auto u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffff) > 0x7f800000)
        return (u >> 16) | 64;
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
#ifdef __aarch64__
using Float16 = __fp16;
#else
using Float16 = _Float16;
#endif
inline float from_fp16(uint16_t bits) noexcept { return std::bit_cast<Float16>(bits); }
inline uint16_t to_fp16(float f) noexcept { return std::bit_cast<uint16_t>(static_cast<Float16>(f)); }
} // namespace tiinyqwen
