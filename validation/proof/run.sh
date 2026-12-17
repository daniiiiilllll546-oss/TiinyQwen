#!/bin/bash
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
set -x
python3 validation/proof/observe.py "$tmp/observed.cpp"
diff -u tests/test_speculative_bit_identity.cpp "$tmp/observed.cpp" || test $? -eq 1
for source in "$tmp/observed.cpp" validation/proof/ple.cpp; do
    g++ -std=c++20 -Og -g1 -fno-rtti -UNDEBUG -Iinclude -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -fno-pie -no-pie "$source" build/asan/libtiinyqwen.a -lcrypto -lpcre2-8 -pthread -o "$tmp/probe"
    ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$tmp/probe"
done
