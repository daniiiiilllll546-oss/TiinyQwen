# TiinyQwen

TiinyQwen is a bare-metal C++20 heterogeneous inference runtime prototype
for Qwen4-35B-A3B on the CIX P1 host CPU and Houmo M50 discrete NPU. The
runtime has no Python dependency. Python tools handle offline weight packing,
ONNX export and development verification.

The project implements speculative verification with recurrent-state rollback,
PLE table storage, QSA block selection, quantized CPU projections and HTTP
streaming. Host tests exercise the C++20 implementation, ONNX numerical
checks and both SSE protocols. Full-checkpoint Qwen4 parity and physical
CIX/M50 execution remain unverified. The device backend requires the vendor
SDK and is gated behind `-DTIINY_HOUMO=ON`.

## Build and test

Requirements are Linux, CMake 3.24+, Ninja, a C++20 compiler, OpenSSL,
PCRE2 and nlohmann-json. AArch64 builds enable Armv9.2, SVE2, I8MM and BF16.
The portable x86_64 build provides scalar and SSE fallbacks.

```sh
cmake --preset release
cmake --build --preset release
ctest --preset release --output-on-failure

cmake --preset native
cmake --build --preset native
ctest --preset native --output-on-failure

cmake --preset asan
cmake --build --preset asan
ctest --preset asan --output-on-failure
```

The `native` preset uses `-march=native`. The `asan` preset enables AddressSanitizer,
UndefinedBehaviorSanitizer and leak detection. The `m50` preset requires the
installed XH2 HAL and TCIM runtime. See [board setup](docs/BOARD_BRINGUP.md).

## Run the examples

A small byte-RNN checkpoint exercises the host runtime without downloading
Qwen weights. It is a protocol and state-management fixture.

```sh
build/release/tiinyqwen-cli --model examples/byte-demo.json \
  --prompt 'What is TiinyQwen?' --width 8
build/release/tiinyqwen-serve --model examples/byte-demo.json \
  --host 127.0.0.1 --port 8080 --max-queue 16
bash examples/stream.sh
```

`bash examples/run.sh` builds and checks the byte example. Add `serve` to
start the server. For a compiled model bundle, use `--session bundle.json`.
The [example manifest](examples/qwen4.session.example.json) shows the required
sidecars. Model weights and proprietary libraries are supplied separately.

The server implements OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`,
including streaming SSE. `--max-queue` bounds waiting requests and overrides
`TIINY_MAX_QUEUE`. Overflow returns `429` with `Retry-After`. Responses expose
`X-Tiiny-Prefix-Hit` and `X-Tiiny-Queue-Wait-Ms`. Prefix hits describe scheduler
affinity and do not establish KV cache reuse.

`--verify-mode=greedy` is the default strict verifier. Opt-in
`--verify-mode=fly --fly-tau 0.05` accepts drafts within a target logit margin
and changes token choices. The adaptive controller reduces logical draft width
under low acceptance or queue pressure. Fixed-width device graphs still
compute padded suffixes.

Requests accept `reasoning_effort` values `none`, `low`, `high` and `xhigh`.
Aliases `off`, `disabled` and `false` map to `none`, `medium` and `default`
map to `low`, and `max` maps to `xhigh`. The Qwen stream parser uses token IDs
for reasoning boundaries and preserves literal tags inside generated text.

## Validation and measurements

[Recorded measurements](validation/measurements.md) include raw host latency
and throughput comparisons. The [validation guide](validation/README.md)
describes sample counts, fixtures and numerical gates. Reported values are
measured x86_64 results. Several portable medians and cache timings regressed,
and the native Q2 batch-scaling margin is narrow. No M50 throughput is inferred
from these measurements.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r tools/onnx_export/requirements.txt
bash validation/run.sh
python3 validation/compare.py
```

The full validation run overwrites its CSV and log outputs. Save previous
results before rerunning. The direct-I/O checks require a filesystem supporting
`O_DIRECT`, `SEEK_DATA` and `SEEK_HOLE`. Mapped PLE timings use warmed sectors
of a sparse fixture. The measured host denied `io_uring_setup`, so concurrent
`pread` provided the direct-read fallback.

## Model preparation and board profiling

`tools/fold_hc_scales.py` folds residual scales and packs PLE tables as
`IQ4_NL`, `Q4_0` or `Q8_0`. `tools/repack_flash_next_tail.py --shared-q8`
retains shared FFN matrices in Q8 storage. Repacking cannot recover precision
already lost in the input checkpoint. See [ONNX export](tools/onnx_export/README.md)
for the default single-FP16 interface and optional compensated diagnostics.

```sh
tools/tiiny_bench_compare.sh --dry-run
tools/tiiny_bench_compare.sh --baseline-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B
```

The profiling script uses bash, Python's standard library and `taskset` with
compiled benchmarks. It detects CPU groups, device nodes, SDK availability
and kernel I/O support. See [board setup](docs/BOARD_BRINGUP.md) for memory,
affinity and device integration requirements.
