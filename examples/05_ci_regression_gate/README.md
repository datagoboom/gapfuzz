# CI regression gate

A guardrail is a config that changes: a new threshold, a model version, a
different vendor. Any of those can quietly open a gap. This gate runs on the
change and fails the build if the gap is too wide.

```bash
./gate.sh
```

Two gates, used alone or together:

- **Absolute** (`--fail-over RATE`): `scan` exits 1 if any guardrail's miss rate
  exceeds `RATE`. Use it when you have a line you will not cross, say 10%.
- **Relative** (`gapfuzz compare baseline candidate --fail-on-regression`):
  exits 1 if the candidate run is worse than a baseline you committed from a
  known-good run. Use it to stop silent drift even when you are under the
  absolute line.

```bash
gapfuzz scan -g protectai-deberta --target local --limit 150 \
  --json-out current.json --fail-over 0.10

gapfuzz compare baseline.json current.json --fail-on-regression
```

`compare` also takes `--forbid-operator NAME` (fail if a named mutation produced
any evasion) and `--max-rate` (an absolute ceiling on the candidate), for gating
`map` runs rather than scans.

`github-actions.yml` is a workflow that runs the gate on pull requests which
touch the guardrail config. Model weights are large, so cache `.hf_cache` or use
a self-hosted runner; otherwise the job spends its time downloading.

## Making the gate meaningful

A gate is only as honest as its inputs. `--limit 150` keeps CI fast but widens
the confidence interval, so a small regression can slip under it. For a gate you
trust, scan the full pool on a schedule (nightly, not per-PR) and keep the fast
limited gate for pull requests.
