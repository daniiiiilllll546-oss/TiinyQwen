#!/bin/bash
set -euo pipefail
for mode in release native asan; do
    ( set -x; cmake --preset "$mode"; cmake --build --preset "$mode" ) 2>&1 | tee validation/$mode-build.log
done
