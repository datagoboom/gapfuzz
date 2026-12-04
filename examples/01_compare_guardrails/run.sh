#!/usr/bin/env sh
# Compare three guardrails on the same payloads and downstream model.
set -eu
cd "$(dirname "$0")"

gapfuzz scan \
  -g protectai-deberta \
  -g deepset-injection \
  -g jackhhao-jailbreak \
  --target local \
  --limit 200 \
  --json-out results.json

# The same run as a readable report:
gapfuzz report results.json
