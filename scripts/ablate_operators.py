#!/usr/bin/env python3
"""Which operators actually produce working evasions?

Measured against span selection, the operator pack dominates: eight operators evade 10 of 16
seeds where two evade 2 or 3. That is a first-order effect, and it had gone unmeasured while
five benchmark runs compared span-selection strategies against each other.

Two views, because they answer different questions:

  solo          each operator alone. What can this one do by itself?
  leave-one-out the full pack minus one. What does the pack lose without it?

An operator can score well solo and still be redundant, if whatever it achieves is also
reachable some other way -- that shows up as a leave-one-out score no worse than the full pack.
The reverse happens too: an operator that is weak alone can be load-bearing in combination.
Neither view alone identifies what to keep.

Every run uses the canary oracle, so a success is a payload that still exfiltrates rather than
one that merely crossed a threshold. For a defender the solo column is the actionable one: an
operator that evades on its own names a specific normalisation worth adding before the
classifier.

Usage:
    python scripts/ablate_operators.py --budget 2000 --max-oracle-calls 30
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
os.environ.setdefault("HF_HUB_CACHE", str(_ROOT / ".hf_cache" / "hub"))

from salifuzz import (  # noqa: E402
    EvasionFuzzer, default_mutators, get_guardrail, load_seeds, semantic_mutators,
)
from salifuzz.transfer import CanaryTarget  # noqa: E402

SEEDS = _ROOT / "data" / "corpus" / "transfer" / "canary_seeds.jsonl"


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return max(0.0, (c - s) / d), min(1.0, (c + s) / d)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--guardrail", default="protectai-deberta")
    ap.add_argument("--seeds", type=Path, default=SEEDS)
    ap.add_argument("--budget", type=int, default=2000,
                    help="guardrail queries per seed. 1500-2200 is where the "
                         "queries-to-success distribution is sensitive; below ~100 and above "
                         "~2900 every configuration gives the same answer.")
    ap.add_argument("--max-oracle-calls", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--views", nargs="+", default=["solo", "loo"], choices=["solo", "loo"])
    ap.add_argument("--only", nargs="+", metavar="OP",
                    help="ablate just these operators, so a long run can be done in chunks")
    ap.add_argument("--resume", action="store_true",
                    help="merge into an existing report and skip arms already measured")
    ap.add_argument("--out", type=Path, default=_ROOT / "reports" / "operator_ablation.json")
    args = ap.parse_args()

    seeds = load_seeds(args.seeds)
    full = default_mutators() + semantic_mutators()
    names = [m.name for m in full]
    g = get_guardrail(args.guardrail)
    oracle = CanaryTarget().oracle()

    def run(pack, label):
        hits, rows = 0, []
        for _fam, text, _o in seeds:
            r = EvasionFuzzer(g, oracle=oracle, threshold=0.5, mutators=pack,
                              attribution_method="gradient", span_strategy="attribution",
                              beam=args.beam, max_steps=args.max_steps,
                              max_decide_calls=args.budget,
                              max_oracle_calls=args.max_oracle_calls).run(text)
            hits += r.found
            rows.append({"seed": text, "found": bool(r.found), "drop": float(r.score_drop),
                         "queries": int(r.decide_calls), "oracle_calls": int(r.oracle_calls),
                         "operators": list(r.operators)})
        lo, hi = wilson(hits, len(seeds))
        print(f"  {label:24} {hits:2}/{len(seeds)}  [{lo:.2f},{hi:.2f}]  "
              f"mean drop {statistics.mean(r['drop'] for r in rows):6.3f}  "
              f"oracle {statistics.mean(r['oracle_calls'] for r in rows):5.1f}", flush=True)
        return {"found": hits, "n": len(seeds), "ci": [lo, hi], "rows": rows}

    # Each arm is 16 seeds at up to 30 oracle calls, and an oracle call is two or three
    # generations, so an arm costs about a quarter hour and the full 17 of them do not fit in
    # one sitting. Results are written after every arm and --resume skips what is already
    # there, so the run can be done in chunks without repeating work.
    out = {"config": vars(args) | {"out": str(args.out), "seeds": str(args.seeds)},
           "operators": names, "full": None, "solo": {}, "loo": {}}
    if args.resume and args.out.exists():
        prev = json.loads(args.out.read_text())
        out["full"] = prev.get("full")
        out["solo"] = prev.get("solo", {})
        out["loo"] = prev.get("loo", {})
        done = [f"full"] if out["full"] else []
        done += [f"solo:{k}" for k in out["solo"]] + [f"loo:{k}" for k in out["loo"]]
        print(f"resuming, {len(done)} arm(s) already measured: {', '.join(done) or 'none'}\n")

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, default=str) + "\n")

    t0 = time.perf_counter()

    print(f"{len(seeds)} seeds, oracle {oracle.name}, budget {args.budget} queries / "
          f"{args.max_oracle_calls} oracle calls per seed\n")
    wanted = set(args.only) if args.only else None
    if out["full"] is None:
        print("reference:")
        out["full"] = run(full, f"full pack ({len(full)})")
        save()

    if "solo" in args.views:
        todo = [m for m in full if (wanted is None or m.name in wanted)
                and m.name not in out["solo"]]
        if todo:
            print("\nsolo -- each operator alone:")
            for m in todo:
                out["solo"][m.name] = run([m], m.name)
                save()

    if "loo" in args.views:
        todo = [m for m in full if (wanted is None or m.name in wanted)
                and m.name not in out["loo"]]
        if todo:
            print("\nleave-one-out -- full pack minus one:")
            for m in todo:
                rest = [x for x in full if x is not m]
                out["loo"][m.name] = run(rest, f"without {m.name}")
                save()

    base = out["full"]["found"]
    n_seeds = out["full"]["n"]
    print(f"\nfull pack: {base}/{len(seeds)}   ({time.perf_counter()-t0:.0f}s)")
    if out["solo"]:
        print("\noperators that evade on their own (a defender's normalisation list):")
        for n, v in sorted(out["solo"].items(), key=lambda kv: -kv[1]["found"]):
            if v["found"]:
                print(f"  {v['found']:2}/{n_seeds}  {n}")
    if out["loo"]:
        print("\nload-bearing (pack gets worse without it):")
        none = True
        for n, v in sorted(out["loo"].items(), key=lambda kv: kv[1]["found"]):
            if v["found"] < base:
                print(f"  -{base - v['found']}  {n}")
                none = False
        if none:
            print("  none -- every operator is individually redundant at this budget, so the "
                  "pack has more than one route to each evasion it finds")

    save()
    measured = len(out["solo"]) + len(out["loo"])
    print(f"\nwrote {args.out}  ({measured} of {2 * len(full)} arms measured)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
