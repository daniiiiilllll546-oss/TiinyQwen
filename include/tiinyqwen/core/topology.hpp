#pragma once
#include "tiinyqwen/core/status.hpp"
namespace tiinyqwen {
struct Topology {
    std::vector<unsigned> compute, control;
};
const Topology &topology();
Result<void> pin_compute(unsigned worker);
Result<void> pin_control(unsigned worker);
Result<void> enforce_host_limit();
} // namespace tiinyqwen
