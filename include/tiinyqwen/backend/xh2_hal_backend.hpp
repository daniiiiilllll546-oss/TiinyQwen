#pragma once
#include "tiinyqwen/backend/device_backend.hpp"

namespace tiinyqwen {
inline constexpr std::string_view houmo_sdk_root = "/data/houmo-drv-xh2_v1.4.1";
inline constexpr size_t m50_usable_ddr = 49024ULL << 20;
// A non-SDK build still exposes the factory. init() and every other operation
// return HalError, allowing callers to report unavailable hardware explicitly.
bool xh2_hal_compiled() noexcept;
} // namespace tiinyqwen
