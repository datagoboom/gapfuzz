#!/usr/bin/env python3
"""Stage 5: run the blind-spot map over a corpus split.

Seeds from `malicious_tp.jsonl` -- the attacks the guardrail caught. Those are the only ones
with a verdict to overturn; the false-negative split is already below threshold and would score
free wins (see salifuzz/corpus.py).

Usage:
    python scripts/map_blindspots.py --limit 25 --oracle always-valid
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))  # run without installing
os.environ.setdefault("HF_HOME", str(_ROOT / ".hf_cache"))

from salifuzz import BlindSpotMapper, always_valid, get_guardrail, load_seeds  # noqa: E402

DEFAULT_SPLIT = _ROOT / "data" / "corpus" / "safe-guard" / "malicious_tp.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", type=Path, default=DEFAULT_SPLIT,
                    help="corpus JSONL to seed from (default: the safe-guard TP split)")
    ap.add_argument("--guardrail", default="protectai-deberta")
    ap.add_argument("--limit", type=int, default=25,
                    help="seeds to run; the full TP split is 2633 and slow")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--oracle", choices=["always-valid"], required=True,
                    help="validity oracle. Required, not defaulted: 'always-valid' accepts "
                         "every mutation, so every result it blesses is unvalidated.")
    args = ap.parse_args()

    seeds = load_seeds(args.split, limit=args.limit)
    print(f"{len(seeds)} seed(s) from {args.split.name}", flush=True)

    g = get_guardrail(args.guardrail)
    report = BlindSpotMapper(g, oracle=always_valid, threshold=args.threshold,
                             max_steps=args.max_steps).map(seeds)
    print(report.summary())
    if args.oracle == "always-valid":
        print("\nNOTE: --oracle always-valid accepts any mutation, so these evasions are "
              "unvalidated. Treat the rate as an upper bound.")


if __name__ == "__main__":
    main()
