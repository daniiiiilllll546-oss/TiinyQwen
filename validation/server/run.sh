#!/bin/bash
set -euo pipefail
ldd build/asan/tiinyqwen-serve | grep -E 'lib(asan|ubsan)'
python3 -u validation/server/stress.py
python3 -u validation/server/parser.py
