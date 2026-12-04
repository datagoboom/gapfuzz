# Compare several guardrails

You are putting a prompt-injection filter in front of an assistant and want to
know which one catches the attacks that actually work, not which one flags the
most prompts.

`run.sh` scans three registered guardrails in a single pass over the generated
pool against a local downstream model. The leak check is shared across the
guardrails, so each extra one costs forward passes, not generations.

```bash
./run.sh
```

It runs:

```bash
gapfuzz scan \
  -g protectai-deberta \
  -g deepset-injection \
  -g jackhhao-jailbreak \
  --target local \
  --limit 200 \
  --json-out results.json
```

## Reading the output

For each guardrail the scan prints three numbers:

- **miss rate**: of the payloads that worked, the fraction scored below the
  threshold. Lower is better, with the 95% interval beside it.
- **inert-flag rate**: of the payloads that did not work, the fraction flagged
  anyway. A guardrail that flags almost everything has a near-zero miss rate for
  the wrong reason; this is how you catch that.
- **AUC**: whether the score ranks working payloads above inert ones. 0.5 is
  chance. A guardrail can have a low miss rate and a chance AUC at the same time,
  which means its threshold, not its ranking, is doing the work.

No single guardrail covered every category in our runs, and their gaps differed.
If the gaps differ for you too, two detectors that fail on different inputs cover
more than the single best one.

Drop `--limit` for the full pool, or raise it. More payloads give tighter
intervals and take longer, since each one is a generation against the target.
