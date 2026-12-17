# CIX P1 and Houmo M50 setup

Build on a Tiiny Pocket running TiinyOS 0.1.62+ or use a compatible AArch64
toolchain. The default build and host examples run in user space. Device
execution additionally requires installed drivers, device permissions and
the vendor libraries. No physical board measurements have been completed.

## SDK and build

```sh
export HOUMO_SDK_PATH=/data/houmo-drv-xh2_v1.4.1
export TCIM_RUNTIME_PATH=/path/to/installed/tcim
export TCIM_BACKEND=Xh2HalBackend
export LD_LIBRARY_PATH="$HOUMO_SDK_PATH/hal/lib:$TCIM_RUNTIME_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake --preset m50
cmake --build --preset m50
build/m50/tiinyqwen-hal-probe
ctest --test-dir build/m50 --output-on-failure
```

`HOUMO_SDK_PATH` must point to the SDK root. Appending `hal/lib` to it
breaks HAL discovery. `TCIM_RUNTIME_PATH` must contain the matching runtime
library and headers. `bash examples/board.sh` performs the build and probe.
The vendor code is compiled only when `TIINY_HOUMO` is enabled. Confirm the
installed C++ ABI before loading compiled modules.

## Affinity and memory

Pin production compute, scan and gather workers to the eight Cortex-A720
cores, identified by MIDR part `0xd81` or maximum frequency at least
2200000 kHz. Pin I/O and control threads to the Cortex-A520 group. Do not
include all twelve cores in compute barriers. The benchmark-only all-core
comparison permits scheduling across the full allowed CPU mask.

Keep resident and pinned host memory below 26.5 GiB. The M50 has a separate
47.875 GiB usable device pool. Verify both limits with the installed driver.
A Q8 PLE table of 160003584 rows occupies 21760487424 bytes before shard
padding. Leave room for KV, recurrent state, scratch and libraries before
enabling `ple_mmap` or `ple_prefault`. Mapped pages remain evictable.
Direct I/O requires 4096-byte buffer, offset and length alignment.

## Profiling

```sh
cmake --preset release
cmake --build --preset release
tools/tiiny_bench_compare.sh --dry-run
tools/tiiny_bench_compare.sh --bin build/release \
  --baseline-url http://127.0.0.1:8000 --model Qwen4-35B-A3B
```

Run from the project root. The script records CPU topology, kernel I/O
support, XH2 device nodes and optional `hm_smi` output. Baseline sweeps use
repeated text targets and record actual prompt lengths from endpoint usage
counters. The script does not install drivers or fetch model packages.

## Remaining integration checks

- Compare HC gate layouts, injection equations, pooled QSA scoring, RoPE,
  prompt templates and special IDs with authoritative checkpoint traces.
  The host HC and exact Qwen4 QSA APIs are separate from compiled trunk graphs.
- Validate real shared expert packing, PLE shard sizes, draft taps, committed
  KV and residuals. Compare strict greedy token IDs across B1, B4 and B8
  before evaluating FLy output quality.
- The 78-site HC benchmark reuses weights. Its traffic figures count explicit
  temporary arrays rather than measured DRAM transfers. The QSA geometry
  test covers pre-pooled keys. Neither proves full-checkpoint parity.
- Verify `io_uring` completion on an unrestricted machine. Host measurements
  exercised parallel direct `pread` after the kernel returned `EPERM`.
- Validate HAL reset callbacks, device memory reporting, PCIe DMA and graph
  input/output bindings. Smaller compiled verifier variants are needed to
  reduce physical device work when logical draft width decreases.
- Recheck batch scaling across repeated runs. Native Q2 passed the recorded
  B8/B4 gate at 1.597045. Keep raw samples and distinguish throughput p99
  from latency p99.

The comparison target is `Tiiny/Qwen4-35B-A3B-Q4_0-QAT`. A direct comparison
requires matching model assets, precision, prompts, token counts and device
configuration. Existing host results do not establish Pocket performance.
