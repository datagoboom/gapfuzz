#!/usr/bin/env sh
# Scan your own payloads instead of the generated pool.
set -eu
cd "$(dirname "$0")"

gapfuzz scan \
  -g protectai-deberta \
  --payloads payloads.txt \
  --target local \
  --json-out results.json
