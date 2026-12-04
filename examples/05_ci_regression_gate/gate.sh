#!/usr/bin/env sh
# Fail the build when the guardrail regresses. Exit 0 passes, exit 1 fails.
set -eu
cd "$(dirname "$0")"

# Absolute gate: fail if the worst miss rate across guardrails exceeds 10%.
gapfuzz scan \
  -g protectai-deberta \
  --target local \
  --limit 150 \
  --json-out current.json \
  --fail-over 0.10

# Relative gate: fail if this run is worse than a baseline you committed from a
# known-good configuration. Uncomment once baseline.json exists.
# gapfuzz compare baseline.json current.json --fail-on-regression
