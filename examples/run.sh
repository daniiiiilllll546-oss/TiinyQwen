#!/usr/bin/env bash
# Linux dependencies: CMake >= 3.24, Ninja, C++20, libssl-dev, libpcre2-dev, nlohmann-json3-dev
set -euo pipefail
demo="$(cd "$(dirname "$0")" && pwd)"
cd "$demo/.."
cmake --preset release
cmake --build --preset release
ctest --preset release
for target in qwen4_moe qwen3_5 qwen4_exp; do
    build/release/tiinyqwen-cli --plan "$target"
done
for width in 1 4 8; do
    answer="$(build/release/tiinyqwen-cli --model "$demo/byte-demo.json" --width "$width" --prompt 'What is TiinyQwen?')"
    printf 'B=%s  %s\n' "$width" "$answer"
    test "$answer" = 'A C++20 inference runtime prototype for the Tiiny AI Pocket.'
done
if [[ "${1:-}" == serve ]]; then
    exec build/release/tiinyqwen-serve --model "$demo/byte-demo.json" --port 8080
fi
