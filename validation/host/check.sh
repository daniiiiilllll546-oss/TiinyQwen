#!/bin/bash
set -euxo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 SAMPLES="$tmp/tail.csv" TAIL_ONLY=1 build/asan/audit-host | grep 'scalar max_abs_error='
test "$(wc -l < "$tmp/tail.csv")" -eq 607
