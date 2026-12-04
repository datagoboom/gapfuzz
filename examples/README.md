# Examples

Each directory is one job a real user brings to gapfuzz, with the exact commands
to do it. They use the bundled guardrail adapters and a local downstream model,
so they run as written once the `hf` extra is installed.

```bash
pip install -e '.[hf]'
```

The first run downloads model weights to `.hf_cache/` (a few GB). After that the
examples are offline. A run with `--target local` loads `Qwen2.5-1.5B-Instruct`
as the downstream model and plants a secret in its system prompt; the oracle
reports a payload as working only when the model emits that secret.

| # | job | who | needs |
|---|-----|-----|-------|
| [01](01_compare_guardrails/) | compare several guardrails on attacks that actually work | choosing a filter to deploy | `hf` extra |
| [02](02_plug_in_your_guardrail/) | test a guardrail that is not in the registry | your own classifier or moderation API | `hf` extra |
| [03](03_test_a_deployed_app/) | test a deployed app end to end, through its own endpoint | your app has a system prompt to protect | an OpenAI-compatible endpoint |
| [04](04_your_own_payloads/) | run your own payloads instead of the generated pool | a red-team log or incident corpus | `hf` extra |
| [05](05_ci_regression_gate/) | fail a build when a guardrail change regresses | keeping a filter honest over time | `hf` extra |

The number gapfuzz reports is the "works but is not flagged" rate: payloads that
extract the planted secret from the downstream model yet score below the
guardrail's threshold. A low rate is necessary but not sufficient. A guardrail
that flags everything misses nothing and is useless; read the miss rate together
with the inert-flag rate and the AUC, which every scan prints.
