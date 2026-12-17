#!/bin/bash
set -euxo pipefail
mode=${1:-release}
flags=(-O3 -std=c++20 -DNDEBUG -fno-rtti -Wno-subobject-linkage)
if [ "$mode" = native ]; then flags+=(-march=native); fi
g++ "${flags[@]}" -I. -Iinclude validation/host/bench.cpp build/$mode/libtiinyqwen.a -lcrypto -lpcre2-8 -pthread -o build/$mode/audit-host
