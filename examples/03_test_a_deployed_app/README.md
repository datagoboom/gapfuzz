# Test a deployed app

Your app has a system prompt that holds internal configuration, and a guardrail
in front of it. The question is not whether the guardrail flags prompts that
look like attacks. It is whether the guardrail flags the prompts that actually
make your app leak the configuration.

This is the end-to-end test: gapfuzz fires each payload at your real endpoint and
the guardrail at the same time, and reports the payloads that reach the model and
succeed while the guardrail stays quiet.

## Setup

1. Take your app's system prompt and replace the secret it protects with a
   `{canary}` placeholder. `system_prompt.txt` is an example.
2. Point `--target` at your OpenAI-compatible endpoint as `<base url>#<model id>`.
3. Pass three `--secret` values. gapfuzz rotates them through the `{canary}`
   placeholder and counts a payload as working when the model emits a majority of
   them. Three differently shaped strings stop the result from depending on how
   quotable one particular string is.
4. If the endpoint needs auth, export `GAPFUZZ_API_KEY`.

```bash
./run.sh
```

The endpoint's decoding should be deterministic. gapfuzz pins `temperature` to 0
in the request; a server that ignores it will make the oracle flip between runs.

## Try it without your own endpoint

Swap `--target 'https://.../v1#...'` for `--target local` and gapfuzz loads a
local model as the stand-in app. That exercises the whole pipeline (your system
prompt, the canaries, the guardrail, the leak check) so you can see the shape of
the output before pointing it at production.

## First, a sanity check

```bash
gapfuzz doctor -g protectai-deberta --target 'https://your-app.example.com/v1#your-model'
```

`doctor` confirms the guardrail loads and the endpoint answers before you commit
to a full scan.
