#!/usr/bin/env bash
set -euo pipefail
for api in chat/completions messages; do
    curl -fsSN -H 'Content-Type: application/json' "http://127.0.0.1:8080/v1/$api" \
      --data '{"model":"tiinyqwen-byte","messages":[{"role":"user","content":"What is TiinyQwen?"}],"max_tokens":128,"stream":true,"temperature":0}'
done
