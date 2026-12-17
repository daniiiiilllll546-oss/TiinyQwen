#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
{
    set -x
    grep -rnE "TODO|FIXME|XXX|stub|placeholder|not implemented" src/ tools/ || test $? -eq 1
    grep -n 'mkostemp' src/cache/hybrid_radix_cache.cpp
    grep -m1 'FLAGS = ' build/asan/build.ninja
    grep -m1 'UNDEBUG' build/release/build.ninja
    set +x
} 2>&1 | tee validation/source.log
for mode in release native asan; do
    ( set -x; ctest --preset "$mode" -V ) 2>&1 | tee "validation/$mode.log"
done
( set -x; bash validation/proof/run.sh ) 2>&1 | tee validation/proof/results.log
( set -x; python tools/fold_hc_scales.py --self-test; python tools/onnx_export/verify.py ) 2>&1 | tee validation/onnx.log
( set -x; bash validation/server/run.sh ) 2>&1 | tee validation/server/output.log
( set -x; bash -n tools/tiiny_bench_compare.sh; tools/tiiny_bench_compare.sh --dry-run --baseline-url http://127.0.0.1:8000 ) 2>&1 | tee validation/bringup.log
