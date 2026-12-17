#include "tiinyqwen/core/topology.hpp"
#include <algorithm>
#include <cerrno>
#include <fstream>
#include <sched.h>
#include <sys/resource.h>

namespace tiinyqwen {
namespace {
Topology detect() {
    Topology cpus;
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof allowed, &allowed))
        return {};
    for (unsigned i = 0; i < CPU_SETSIZE; i++) {
        if (!CPU_ISSET(i, &allowed))
            continue;
#ifdef __aarch64__
        const auto base = "/sys/devices/system/cpu/cpu" + std::to_string(i);
        uint64_t midr = 0;
        unsigned khz = 0;
        std::ifstream(base + "/regs/identification/midr_el1") >> std::hex >> midr;
        std::ifstream(base + "/cpufreq/cpuinfo_max_freq") >> khz;
        const auto part = (midr >> 4) & 0xfff;
        if (part == 0xd81 || (!part && khz >= 2200000))
            cpus.compute.push_back(i);
        else if (part == 0xd80 || (!part && khz && khz < 2200000))
            cpus.control.push_back(i);
#else
        if (cpus.compute.size() < 8)
            cpus.compute.push_back(i);
        if (cpus.control.size() < 4)
            cpus.control.push_back(i);
#endif
    }
    return cpus;
}
Result<void> pin(const std::vector<unsigned> &cpus, unsigned worker, unsigned required) {
#ifdef __aarch64__
    if (cpus.size() != required || worker >= required)
        return Error{ErrCode::InvalidArg, 0, "Required CIX CPU set unavailable"};
#else
    (void)required;
#endif
    if (cpus.empty())
        return Error{ErrCode::InvalidArg, 0, "Empty CPU set"};
    cpu_set_t target;
    CPU_ZERO(&target);
    CPU_SET(cpus[worker % cpus.size()], &target);
    if (sched_setaffinity(0, sizeof target, &target))
        return Error{ErrCode::IoError, errno, "sched_setaffinity"};
    return {};
}
} // namespace
const Topology &topology() {
    static const auto cpus = detect();
    return cpus;
}
Result<void> pin_compute(unsigned worker) { return pin(topology().compute, worker, 8); }
Result<void> pin_control(unsigned worker) { return pin(topology().control, worker, 4); }
Result<void> enforce_host_limit() {
#if defined(__aarch64__) && !defined(TIINY_SANITIZED)
    // An address-space ceiling also covers mappings, thread stacks and library allocations.
    rlimit limit{};
    if (getrlimit(RLIMIT_AS, &limit))
        return Error{ErrCode::IoError, errno, "getrlimit"};
    limit.rlim_cur = std::min<rlim_t>(limit.rlim_cur, (53ULL << 29) - 4096);
    if (setrlimit(RLIMIT_AS, &limit))
        return Error{ErrCode::IoError, errno, "setrlimit"};
#endif
    return {};
}
} // namespace tiinyqwen
