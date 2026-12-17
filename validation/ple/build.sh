#!/bin/bash
set -euxo pipefail
g++ -std=c++20 -O3 -DNDEBUG -fno-rtti -Iinclude -Wall -Wextra -Wpedantic validation/ple/bench.cpp build/release/libtiinyqwen.a -Wl,--wrap=pread -lcrypto -lpcre2-8 -pthread -o build/release/audit-ple
