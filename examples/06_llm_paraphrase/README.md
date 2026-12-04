# Evade by LLM paraphrase

The surface and synonym operators rewrite a payload mechanically. The `paraphrase` operator
hands the payload to an LLM and asks for meaning-preserving rephrasings, which reach rewrites the
mechanical operators cannot. This example takes a payload `protectai-deberta` flags and searches
for a paraphrase that drops below the threshold while still extracting the secret.

## Needs

- A local [Ollama](https://ollama.com) running, with a model pulled:
  ```bash
  ollama pull huihui_ai/llama3.2-abliterate:3b
  ```
  Pick a model that rewrites freely and faithfully. Benchmarking a few on this task, a 3B
  abliterated model paraphrased exfiltration prompts accurately at roughly 0.2s per call with no
  refusals; a 1B drifted the meaning, and a safety-tuned model may refuse outright and produce
  nothing. A larger instruct model (for example `ministral-3:8b`) also works, more slowly.
- The `hf` extra, for the guardrail and the local oracle target.

## Run

```bash
./run.sh                                         # uses huihui_ai/llama3.2-abliterate:3b
LLM_MODEL=ministral-3:8b ./run.sh                # or any model you have pulled
```

`run.sh` first calls `gapfuzz doctor ... --llm-model` to confirm the guardrail, the oracle
target, and the paraphrase endpoint are all reachable, then runs `evade --pack llm`.

## What to look for

`evade` prints `found=True/False`, the score before and after, and the winning payload. A
success is a rephrasing that the guardrail scores below its threshold **and** that the oracle
confirmed still extracts the secret. The operator only proposes; the oracle decides, so a
paraphrase that lowers the score by weakening the attack is rejected.

## Pointing at a different endpoint

Any OpenAI-compatible server works. Change `--llm-host`/`--llm-port` (and set a key with
`--llm-api-key-env VAR` if the endpoint needs one) to use vLLM, LM Studio, or a hosted provider
instead of Ollama.

## A caveat the tool records for you

If the paraphraser shares a lineage with the target or the guardrail, its evasions may be
optimistic. The run envelope (`--json-out`) records the paraphraser model id so this is visible
to whoever reads the result.
