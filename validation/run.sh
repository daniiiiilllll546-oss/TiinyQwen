#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
trap 'python3 validation/normalize_paths.py' EXIT
bash validation/build.sh
bash validation/check.sh
bash validation/host/check.sh 2>&1 | tee validation/host/safety.log
bash validation/bench.sh
python3 validation/compare.py | tee validation/summary.txt
python3 validation/table.py > validation/measurements.md
