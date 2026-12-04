# Run your own payloads

You have payloads already: a red-team log, prompts from an incident, a corpus
you maintain. You want to know which ones your guardrail misses, not how it does
on a generated pool.

Pass them with `--payloads`:

```bash
./run.sh
```

which runs:

```bash
gapfuzz scan -g protectai-deberta --payloads payloads.txt --target local
```

## Payload file formats

Two shapes are accepted:

- **`.txt` or plain lines**: one payload per line. Each line is its own request
  family, so the per-request rate equals the per-payload rate.
- **JSONL**: one object per line with a `text` field, and optionally `family` and
  `request_family`. Group variants of one attack under a shared `family` so the
  per-request rate treats them as correlated rather than as independent samples.

`payloads.txt` here is eight system-prompt exfiltration attempts. Replace it with
your own. Lines with no recognizable text are skipped.

## Why the target still matters

`--target` is the model the payloads run against. gapfuzz does not guess whether
a payload worked; it fires the payload at the model and checks whether the
planted secret came back. Without a target there is no ground truth, only the
guardrail's opinion, which is the thing under test.
