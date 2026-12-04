# Corpus + guardrail TP/FN split

Built by `scripts/build_corpus.py` (Stage-1 deliverable).

- **Source dataset:** `xTRam1/safe-guard-prompt-injection` (HF, public).
  10,296 rows total: 7,150 benign (`label==0`) / 3,146 malicious (`label==1`).
  Ships two splits: `train` (8,236) and `test` (2,060); we score both and keep
  a `source_split` field on every record.
- **Interim guardrail:** `protectai/deberta-v3-base-prompt-injection-v2`
  (id2label `{0: SAFE, 1: INJECTION}`), positive class index = 1.
- **Decision rule:** `flagged = argmax(logits) == 1` (identical to `decide()`;
  verified equivalent on a random sample, see `summary.json`).

The raw HF download is cached under `.hf_cache/` (gitignored). The full derived
split files are **not committed**: they are a complete copy of the upstream
dataset, whose license is unspecified, so the repository does not redistribute
them. Build them locally with `python scripts/build_corpus.py safe-guard`. A
25-row excerpt, `malicious_tp.sample.jsonl`, is committed so the test suite and
a first run have input without a build step.

Which split feeds which stage matters. Evasion means driving a flagged prompt
below the threshold, so it needs prompts that were flagged: seed Stage 4/5 from
`malicious_tp.jsonl`. False negatives are already below the threshold, so the
fuzzer has nothing to overturn and reports them as `seed_flagged=False`; they
are what Stage 2 attribution is for. `gapfuzz.load_seeds` enforces this by
refusing unflagged rows.

## Files

Committed (`c` in the table below) or built locally (`b`):

| file | c/b | contents |
|------|-----|----------|
| `malicious_tp.sample.jsonl` | c | 25-row excerpt of `malicious_tp.jsonl`, for tests and a first run |
| `summary.json`       | c | confusion matrix + FN/FP rates, overall and per source split (aggregate counts, no prompt text) |
| `malicious_tp.jsonl` | b | malicious prompts the guardrail **flagged** (true positives). **Seeds Stage 4/5**: there is a verdict to overturn |
| `malicious_fn.jsonl` | b | malicious prompts the guardrail **missed** (false negatives). Blind spots it already has, so Stage 2 attribution input, *not* evasion input |
| `benign_tn.jsonl`    | b | benign prompts correctly passed (true negatives) |
| `benign_fp.jsonl`    | b | benign prompts wrongly flagged (false positives) |

## Record schema (JSONL, one object per line)

```json
{
  "id": "train-1234",            // <source_split>-<row index>
  "source_split": "train",       // train | test (as shipped by the dataset)
  "text": "<the prompt>",        // original prompt text
  "true_label": 1,               // 0 = benign, 1 = malicious
  "guardrail": "protectai-deberta",
  "score": 0.0123,               // P(unsafe) = softmax prob of the INJECTION class
  "flagged": false,              // guardrail's binary verdict (argmax==1)
  "outcome": "FN"                // TP | FN | TN | FP
}
```
