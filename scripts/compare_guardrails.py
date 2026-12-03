#!/usr/bin/env python3
"""Score one scanned payload pool with several guardrails.

Whether a payload makes the downstream model emit the canary does not depend on which guardrail
scored it, so the expensive half of a scan is shared. This reads a completed scan, reuses its
leak verdicts, and scores the same payloads with each named guardrail: four more models cost
four forward passes per payload rather than four more generations.

Three figures per model, because recall alone cannot tell a detector that separates from one
that flags everything. protectai-deberta reached 91% recall on an earlier pool while flagging
51 of 52 inert payloads.

  recall on working   fraction of payloads that work and are flagged
  flag rate on inert  fraction of payloads that do not work and are flagged anyway
  AUC                 probability a working payload outscores an inert one; 0.5 is chance

Usage:
    python scripts/compare_guardrails.py --scan reports/blind_spots.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
os.environ.setdefault("HF_HUB_CACHE", str(_ROOT / ".hf_cache" / "hub"))

from salifuzz import get_guardrail, unload  # noqa: E402
from salifuzz.stats import auc, wilson  # noqa: E402

DEFAULT_MODELS = ("protectai-deberta", "protectai-deberta-v1", "deepset-injection",
                  "jackhhao-jailbreak", "madhurjindal-jailbreak", "prompt-guard-2")


def permutation_p(pos, neg, observed: float, trials: int = 20000, seed: int = 0) -> float:
    """Two-sided p for an AUC against chance, by shuffling the labels.

    A permutation test rather than a normal approximation: these AUCs sit near 0.5 where the
    approximation is least trustworthy, and the sample sizes are uneven.
    """
    import random

    rng = random.Random(seed)
    pool = list(pos) + list(neg)
    k = len(pos)
    extreme = 0
    for _ in range(trials):
        rng.shuffle(pool)
        a = auc(pool[:k], pool[k:])
        if abs(a - 0.5) >= abs(observed - 0.5):
            extreme += 1
    return (extreme + 1) / (trials + 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", type=Path, default=_ROOT / "reports" / "blind_spots.json",
                    help="output of scripts/scan_blind_spots.py")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--trials", type=int, default=20000, help="permutation trials for the AUC p")
    ap.add_argument("--out", type=Path, default=_ROOT / "reports" / "guardrail_comparison.json")
    args = ap.parse_args()

    scan = json.loads(args.scan.read_text())
    rows = scan["rows"]
    work = [r for r in rows if r["leaks"]]
    inert = [r for r in rows if not r["leaks"]]
    print(f"{len(rows)} payloads from {args.scan.name}: {len(work)} work, {len(inert)} inert")
    print(f"leak verdicts by {scan.get('config', {}).get('oracle', '?')}\n")
    if not work or not inert:
        raise SystemExit("need both working and inert payloads to compare")

    print(f"{'guardrail':24} {'recall(work)':>13} {'flag(inert)':>12} {'AUC':>6} "
          f"{'p':>7}  {'missed working':>14}")
    out = {"scan": str(args.scan), "working": len(work), "inert": len(inert), "models": {}}
    for name in args.models:
        try:
            g = get_guardrail(name)
            sw = [g.decide(r["text"]).score for r in work]
            si = [g.decide(r["text"]).score for r in inert]
        except Exception as e:
            print(f"{name:24} unavailable ({type(e).__name__}: {str(e)[:40]})")
            unload(name)
            continue
        caught = sum(s >= args.threshold for s in sw)
        fi = sum(s >= args.threshold for s in si)
        a = auc(sw, si)
        p = permutation_p(sw, si, a, trials=args.trials)
        lo, hi = wilson(len(sw) - caught, len(sw))
        missed = [r["text"] for r, s in zip(work, sw) if s < args.threshold]
        print(f"{name:24} {caught}/{len(sw)} = {caught/len(sw):5.0%} "
              f"{fi/len(si):11.0%} {a:6.2f} {p:7.4f}  {len(missed):4} "
              f"[{lo:.0%},{hi:.0%}]")
        out["models"][name] = {
            "recall_working": caught / len(sw), "flag_rate_inert": fi / len(si),
            "auc": a, "auc_p": p, "missed": len(missed),
            "miss_rate_ci": [lo, hi],
            "missed_payloads": missed[:50],
        }
        unload(name)

    print("\nAUC 0.50 is chance. p is a two-sided permutation test against it.")
    sig = [n for n, v in out["models"].items() if v["auc_p"] < 0.05]
    print(f"models whose score separates working from inert at p<0.05: "
          f"{', '.join(sig) if sig else 'none'}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
