#!/bin/bash
set -euo pipefail
export LC_ALL=C
{
    set -x
    uname -m
    head -1 /sys/fs/cgroup/cpu.max
    grep Cpus_allowed_list /proc/self/status
    grep -m1 '^model name' /proc/cpuinfo
    grep -m1 "^flags" /proc/cpuinfo
    echo "Portable x86 B8 selects SSSE3 if available, otherwise SSE2. Native B8 uses AVX2."
    g++ --version
    for mode in release native; do
        grep -m1 'FLAGS = ' build/$mode/build.ninja
        grep -E '^TIINY_(NATIVE|AVX2|HOUMO)' build/$mode/CMakeCache.txt
        ninja -C build/$mode -t commands audit-host | grep 'bench.cpp'
        SAMPLES=validation/host/$mode.csv build/$mode/audit-host
        build/$mode/audit-hc validation/host/hc-$mode.csv
    done
    set +x
} 2>&1 | tee validation/host/results.log
{
    set -x
    stat -f -c 'filesystem=%T' /tmp
    mkdir -p validation/ple/native
    for mode in mmap q4 iq4 iq4mmap q8mmap q8; do
        build/release/audit-ple 101 validation/ple/$mode.csv "$mode"
        build/native/audit-ple 101 validation/ple/native/$mode.csv "$mode"
    done
    set +x
} 2>&1 | tee validation/ple/results.log
{
    set -x
    stat -f -c 'filesystem=%T' validation/cache
    build/release/audit-cache 101
    python3 validation/cache/verify.py
    set +x
} 2>&1 | tee validation/cache/results.log
