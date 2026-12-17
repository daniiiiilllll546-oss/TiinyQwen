#!/usr/bin/env bash
# Requires the Pocket's TCIM runtime and the native v1.4.1 HAL.
set -euo pipefail
demo="$(cd "$(dirname "$0")" && pwd)"
cd "$demo/.."
export HOUMO_SDK_PATH=/data/houmo-drv-xh2_v1.4.1
: "${TCIM_RUNTIME_PATH:?Set TCIM_RUNTIME_PATH to the TCIM runtime root}"
export TCIM_BACKEND=Xh2HalBackend
export LD_LIBRARY_PATH="$HOUMO_SDK_PATH/hal/lib:$TCIM_RUNTIME_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake --preset m50
cmake --build --preset m50
build/m50/tiinyqwen-hal-probe "$@"
ctest --test-dir build/m50 --output-on-failure
build/m50/tiinyqwen-cpu-bench
