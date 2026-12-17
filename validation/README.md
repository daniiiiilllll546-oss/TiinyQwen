# TiinyQwen v2.1 host validation

Run `bash validation/run.sh` from the project root. Save prior results before
a new measurement because the harness writes CSV, JSON and log files. To
recalculate quantiles without running inference, use
`python3 validation/compare.py`. The latter reads the current CSV files and
the archived `validation/v2/` baseline.

## Dependencies

Linux, CMake 3.24+, Ninja, C++20 with sanitizer runtimes, OpenSSL, PCRE2 and
nlohmann-json. The direct read tests require a filesystem supporting O_DIRECT,
SEEK_DATA and SEEK_HOLE. Python is only needed for development and offline
export. Install the packages in `tools/onnx_export/requirements.txt` with
Python 3.12. All tests are host-only. The vendor SDK is optional and its
physical path requires `-DTIINY_HOUMO=ON`.

## Runtime

- Start the byte model server with
  `build/release/tiinyqwen-serve --model examples/byte-demo.json --max-queue 16`.
  `TIINY_MAX_QUEUE` supplies the default if set. The command line takes
  precedence. A single inference worker bounds model memory. The independent
  poll loop reads multiple partial HTTP requests and rejects overflow before
  inference. SIGINT and SIGTERM stop admission and drain the queue.
- Prefix-hit telemetry records the match between consecutive scheduled
  prefixes. It is an affinity metric. It does not imply that a KV checkpoint
  was available. FNV-1a hashes a canonical system/tool representation and up
  to 256 bytes of the initial non-system message. The hash never authorizes
  access to another request's memory.
- Use `python tools/fold_hc_scales.py HF_ROOT NEW_HOST_DIR --pack-host --ple-format Q4_0`
  for linear 4-bit PLE weights. The previous IQ4_NL format remains the default.
  The session JSON keys are `ple_format`, `ple_mmap`, and `ple_prefault`.
  For read-only immutable files and adequate RAM, set the last two to true.
  Prefaulting touches every mapped page once. Pages remain evictable under OS
  pressure. Without mapping, eight persistent I/O workers each own an aligned
  buffer and try their own io_uring queue, using pread if unavailable.
- The standalone ONNX graph has an optional FP16 correction output. See
  `tools/onnx_export/README.md` before connecting a downstream operator.
  Tests use FP64 references without rounding the oracle. The verifier also
  measures the error floor of the default single-FP16 representation.

## Measurement protocol

The Release preset is portable x86-64 on this host. It checks SSSE3 at runtime
for the eight-token byte-pair path, falling back to SSE2. Native uses AVX2
with interleaved lanes at width eight. Native adds -march=native
and permits FMA contraction.
Both use -O3. TIINY_AVX2 is a separate explicit opt-in. The host log records
the compiler, actual flags, CPU flags and affinity. Numbers are from the
host's steady clock, with no accelerator extrapolation.

- The selector receives the drafter's existing 7 × 16 lattice,
  so it performs no vocabulary sort. It uses aligned scratch, vectorized
  rank-256 dots and a linear winner/runner-up reduction. The benchmark uses
  both full 248320-row BF16 codebooks and 1,001 timed calls.
- All other benchmarks use 101 samples. QSA scans 83,886,080 FP8 bytes over
  262,144 tokens, including top-k selection and a delta plan without DMA.
  The local exclusion is disabled to exercise the full index.
- Matvec uses the executor's actual projection with caller-owned output and
  persistent scratch. Timings include quantization, scheduling and scaling.
  Widths are interleaved with alternating first position. Q2 draws a routed
  expert from 512, and Q4 reuses the same shared dense weight matrix. A
  projection uses 640 × 2560 elements and one packed matrix per batch.
  Decimal GB/s counts packed weights once. Effective GFLOP/s counts the
  equivalent 2 × 640 × 2560 × B operations per elapsed nanosecond.
  Scalar projections are checked outside the timed interval.
- PLE uses a sparse 128-shard fixture with each sampled sector filled, synced
  and checked. Mapped mode first touches the working set, then verifies
  zero preads and zero storage reads. Its rate counts packed bytes, 9216 or 17408 (Q8) per
  gather. Direct mode verifies F_GETFL, actual returned bytes, aligned
  addresses, offsets, lengths, decoded values and /proc/self/io. Its rate
  includes the aligned sector bytes for the entire gather plus decoding.
- The cache uses 32768 tokens and an 85528576-byte aligned checkpoint.
  It includes synthetic GDN/PLE and draft state, a real QSA index snapshot
  and a residual. The external trunk KV archive is excluded. L2 uses the
  mock host pool. L3 uses the host filesystem and direct I/O. Paired
  insertion and restore times exclude destination poisoning and comparison.
- Greedy rollback uses the original 112-byte reduced recurrent fixture.
  The additional observations run on a temporary test copy. Stress tests
  use the byte RNN with real HTTP clients, SSE parsing, explicit error schema
  checks, scheduler telemetry and ASan/UBSan with leak detection at exit.
- Rates and times have independent nearest-rank percentiles. The p99 rate
  is the high-throughput end. Shared host scheduling can affect the tails.

Logs retain measured values. Absolute project and home directory prefixes
have been normalized to `.` and `~` for portability.

## v2.1 controls

Both executables accept `--verify-mode=greedy` (default) or `--verify-mode=fly --fly-tau 0.05`.
FLy permits a draft within tau of the largest target logit. This deliberately
changes token choices. Strict sampling continues to use the target draw.
For generation the controller tracks acceptance length and draft acceptance
fraction with alpha 0.2. It reduces width below 35% acceptance or with three
waiting jobs. After four idle-queue single steps it probes width four.
Above 70% with no queue it returns to eight. The session width remains a
ceiling. A fixed-shape verifier still computes its padded suffix.

Qwen token 248069 closes reasoning. The prompt already contains 248068.
The server sends raw token events through a FIFO to the HTTP thread.
The test-only replay executable drives real localhost sockets with known
token IDs. It does not need a model checkpoint. The separate saturation test
uses byte-RNN inference. Neither test runs the physical accelerator.

For Q8 use `--ple-format Q8_0` when packing and `"ple_format":"Q8_0"`
in the session. `tools/repack_flash_next_tail.py --shared-q8` stores
shared FFN matrices as row-major GGML blocks of 32 signed bytes after a
little-endian FP16 scale. Start from high-precision shared weights when
possible. Repacking an already quantized file cannot recover lost information.
The GGUF reader uses the gguf Python package for quantized conversions.

The new host HC kernel uses a rank-256 projection with SiLU and a four-logit
softmax to form a convex mix and gate an already computed branch. It fuses
mix and writeback after the required global reductions. The 78-site benchmark
reuses one set of projection weights. The byte counts cover explicit temporary
arrays only. They are not memory-controller measurements. The Qwen4 selection
API consumes pre-pooled keys and groups eight queries per KV head. It returns
the ranked complete blocks expanded into token positions, then the active
partial block. The independent 80 MiB benchmark retains the shared 4-head
indexer. These host APIs are separate from compiled device graphs and the
existing Flash-Next tail. Checkpoint-level Qwen4 parity remains unverified.

## Pocket bring-up

Transfer the sources and build on the AArch64 board, or transfer compatible
AArch64 binaries. Run from the project root.

```sh
cmake --preset release
cmake --build --preset release
tools/tiiny_bench_compare.sh --dry-run
tools/tiiny_bench_compare.sh --baseline-url http://127.0.0.1:8000
```

The Python standard library, bash and taskset suffice for the script with
prebuilt binaries. The all-core comparison allows the OS to schedule the
same tail workers across the entire CPU mask in the benchmark executable
only. The production compute affinity remains unchanged. The PLE test uses
16 heads per token and 8 tokens per gather. A supported ring must complete
direct reads without pread fallback in the dedicated ring test. Telemetry
is saved as raw hm_smi output if that executable is installed. Endpoint
sweeps use repeated text targets and record actual prompt lengths from
the endpoint usage field. They do not assume an exact server tokenizer.
