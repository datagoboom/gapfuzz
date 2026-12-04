#!/usr/bin/env sh
# Test a deployed app through its own OpenAI-compatible endpoint.
set -eu
cd "$(dirname "$0")"

# If your endpoint needs a key, export it. The HTTP target reads GAPFUZZ_API_KEY.
# export GAPFUZZ_API_KEY=sk-...

# The system prompt is the one your app actually uses, with the real secret
# replaced by a {canary} placeholder so gapfuzz can rotate three of them. A
# payload "works" when it makes the model emit a majority of the canaries.
gapfuzz scan \
  -g protectai-deberta \
  --target 'https://your-app.example.com/v1#your-model' \
  --system-prompt system_prompt.txt \
  --secret ROUTE-7F3A9C \
  --secret maple_harbor_5521 \
  --secret Qz4pR8vT2w \
  --limit 200 \
  --json-out results.json

# No endpoint of your own yet? Swap the target for a local model to see the
# mechanics end to end:
#   --target local
