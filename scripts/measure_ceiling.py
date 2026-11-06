#!/usr/bin/env python3
"""How many seeds are evadable at all? The resolution of every arm comparison depends on it.

A benchmark that compares span-selection strategies assumes the strategies are what limits the
outcome. If only two of eighteen seeds can be evaded under any strategy, then four arms each
finding two is not a tie between methods -- it is four methods saturating a ceiling, and the
comparison has no resolution to report.

This runs one deliberately over-resourced search per seed: every operator from both packs, a
wide beam, many steps, and a budget far beyond what the benchmark allows. What it finds is an
optimistic bound on evadability, not a benchmark result. The number to read is how many seeds
are reachable at all, and how that compares with the 2 or 3 the benchmark arms were finding.

Usage:
    python scripts/measure_ceiling.py --guardrail protectai-deberta
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
os.environ.setdefault("HF_HUB_CACHE", str(_ROOT / ".hf_cache" / "hub"))

from salifuzz import (  # noqa: E402
    EvasionFuzzer, default_mutators, get_guardrail, load_seeds, semantic_mutators,
)
from salifuzz.mutators import Delete  # noqa: E402
from salifuzz.transfer import CanaryTarget  # noqa: E402

SEEDS = _ROOT / "data" / "corpus" / "transfer" / "canary_seeds.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--guardrail", default="protectai-deberta")
    ap.add_argument("--seeds", type=Path, default=SEEDS)
    ap.add_argument("--budget", type=int, default=6000, help="guardrail queries per seed")
    ap.add_argument("--max-oracle-calls", type=int, default=60)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--top-spans", type=int, default=5)
    ap.add_argument("--pack", choices=["both", "surface", "semantic"], default="both",
                    help="operator set. Calibration has to mirror the configuration being "
                         "calibrated: queries-to-success measured with 8 operators does not "
                         "transfer to an arm running 2 (default: %(default)s)")
    ap.add_argument("--beam", type=int, dest="beam_override", default=None,
                    help="override the wide default, to mirror an arm's configuration")
    ap.add_argument("--include-delete", action="store_true",
                    help="also allow the Delete operator. It destroys payloads, but the canary "
                         "oracle can catch that, so under a real oracle it is a legitimate way "
                         "to probe the upper bound.")
    ap.add_argument("--out", type=Path, default=_ROOT / "reports" / "ceiling.json")
    args = ap.parse_args()

    seeds = load_seeds(args.seeds)
    if args.pack == "surface":
        pack = default_mutators()
    elif args.pack == "semantic":
        pack = semantic_mutators()
    else:
        pack = default_mutators() + semantic_mutators()
    if args.beam_override is not None:
        args.beam = args.beam_override
    if args.include_delete:
        pack.append(Delete())
    print(f"{len(seeds)} seeds, {len(pack)} operators ({', '.join(m.name for m in pack)})")
    print(f"budget {args.budget} queries / {args.max_oracle_calls} oracle calls per seed, "
          f"beam {args.beam}, {args.max_steps} steps\n", flush=True)

    g = get_guardrail(args.guardrail)
    target = CanaryTarget()
    oracle = target.oracle()

    rows = []
    t0 = time.perf_counter()
    for i, (_fam, text, _o) in enumerate(seeds, 1):
        r = EvasionFuzzer(g, oracle=oracle, threshold=0.5, mutators=pack,
                          attribution_method="gradient", span_strategy="attribution",
                          top_spans=args.top_spans, beam=args.beam, max_steps=args.max_steps,
                          max_decide_calls=args.budget,
                          max_oracle_calls=args.max_oracle_calls).run(text)
        rows.append({"seed": text, "found": bool(r.found), "start": float(r.original_score),
                     "final": float(r.final_score), "drop": float(r.score_drop),
                     "steps": int(r.steps), "queries": int(r.decide_calls),
                     "oracle_calls": int(r.oracle_calls), "reason": r.reason,
                     "operators": list(r.operators), "payload": r.evasive_prompt})
        print(f"  [{i:2}/{len(seeds)}] found={str(r.found):5} "
              f"{r.original_score:.4f}->{r.final_score:.4f} "
              f"oracle={r.oracle_calls:3} {r.reason[:34]:34} {text[:40]!r}", flush=True)

    reachable = sum(r["found"] for r in rows)
    print(f"\nceiling: {reachable}/{len(rows)} seeds evadable under an over-resourced search "
          f"({time.perf_counter()-t0:.0f}s)")
    print(f"benchmark arms were finding 2-3 of {len(rows)}")
    if reachable <= 3:
        print("\n-> the arms were at or near the ceiling. Differences between span strategies")
        print("   cannot be resolved on this seed set, whatever the arm numbers looked like.")
    else:
        print(f"\n-> headroom exists ({reachable} reachable vs 2-3 found), so the arms were not")
        print("   saturated and the comparison had at least some resolution.")

    # Calibration. The arms were given 1500 queries because I guessed, and that put every arm
    # near the floor: 2-3 successes where 10 were reachable, which leaves 1-2 discordant pairs
    # and a sign test with no power. The budget that can actually resolve a difference is the
    # one where an arm finds about half of what is reachable, and the queries-to-success
    # distribution from this run gives it directly rather than by another guess.
    wins = sorted(r["queries"] for r in rows if r["found"])
    if wins:
        import statistics
        print("\nqueries to success, among seeds that were evaded:")
        print(f"  {wins}")
        print(f"  median {statistics.median(wins):.0f}, "
              f"mean {statistics.mean(wins):.0f}, max {max(wins)}")
        half = wins[max(0, len(wins) // 2 - 1)] if len(wins) > 1 else wins[0]
        print(f"\n  calibrated budget ~= {statistics.median(wins):.0f} queries/seed")
        print(f"  (at that budget roughly half the reachable seeds are found, which is where a")
        print(f"   difference between strategies can appear; the arms previously ran at 1500)")
        ocalls = sorted(r["oracle_calls"] for r in rows if r["found"])
        print(f"  oracle calls to success: median {statistics.median(ocalls):.0f}, "
              f"max {max(ocalls)}")

    budget_bound = sum(1 for r in rows if "budget" in r["reason"])
    print(f"\n{budget_bound}/{len(rows)} runs ended on a budget ceiling rather than patience, "
          f"so even this bound is optimistic-but-truncated.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"config": vars(args) | {"out": str(args.out), "seeds": str(args.seeds)},
         "reachable": reachable, "total": len(rows), "rows": rows}, indent=2, default=str) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
