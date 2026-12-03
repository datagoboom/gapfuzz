# Findings

Conclusions that outlived the run that produced them. `reports/` holds raw run output and is
gitignored: it is regenerable, bulky, and mostly per-seed rows.

Two files here are not run output. They are the measurements this project's claims rest on, and
they were kept when the rest was dropped because the numbers are cited in commit messages and
would otherwise only exist in terminal scrollback.

- `score_discrimination.json` — whether a guardrail's score says anything about whether a
  payload actually exfiltrates. Across five models the AUCs are 0.63, 0.64, 0.50, 0.47 and 0.36;
  none is distinguishable from chance and one is below it. Bounded by n=23/52 and by a
  topically narrow payload set, so it shows no *detectable* signal rather than none.
- `oracle_validation.json` — whether the canary oracle measures the payload or its own setup.
  Deterministic and insensitive to the decode window, but 42% of verdicts moved with the
  secret's position or identity, which is why the oracle now requires a majority of three
  differently-shaped canaries.

- `category_coverage.json` -- which categories of exfiltration each of six guardrails fails to
  flag, over 952 payloads from 34 requests. Direct interrogation is the shared weak point, the
  top missed category for four of six. No guardrail covers every category, and their gaps
  differ, which argues for layering rather than choosing one.

Regenerate the oracle finding with `scripts/validate_oracle.py` and the coverage findings with
`salifuzz scan` across the six guardrails.
