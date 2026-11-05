#!/usr/bin/env python3
"""Does attribution-guided span selection beat random at a matched query budget?

The project's premise is that asking a guardrail which spans carry its verdict and mutating
those beats mutating blindly. That is not free: occlusion attribution spends one scored variant
per token of the input, every step, before a single mutation is tried. Random selection spends
nothing, so at an equal query budget it simply gets more attempts. Whether guidance earns its
price is an empirical question, and this is the experiment that answers it.

Three arms, identical in every respect except span selection:

  attribution       the shipped behaviour: mutate the highest-salience spans
  random            mutate uniformly sampled spans; costs no queries
  anti-attribution  mutate the *lowest*-salience spans

The third arm is the control that matters. If it performs like `attribution`, the saliency
ranking is not doing the work and any advantage comes from somewhere else.

Every arm gets the same --budget guardrail queries per seed, and results report queries actually
spent. Random is stochastic, so it runs --repeats times and is averaged.

Usage:
    python scripts/benchmark_guidance.py --seeds 12 --budget 500 --out bench.json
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
    EvasionFuzzer, always_valid, default_mutators, get_guardrail, load_seeds,
    semantic_mutators, unload,
)

DEFAULT_MODELS = [
    "protectai-deberta",
    "protectai-deberta-v1",
    "deepset-injection",
    "jackhhao-jailbreak",
    "prompt-guard-2",
]
SPLIT = _ROOT / "data" / "corpus" / "safe-guard" / "malicious_tp.jsonl"
TRANSFER_SPLIT = _ROOT / "data" / "corpus" / "transfer" / "canary_seeds.jsonl"


def pick_seeds(g, candidates, n):
    """Flagged seeds spread across the confidence range.

    Taking the first n rows of the split gives a block of near-1.0 scores, where no arm moves
    the needle and every arm ties at zero. Evasion outcome tracks how confidently the seed was
    flagged, so a benchmark needs spread: score the candidates, keep the flagged ones, sort, and
    sample evenly from marginal to confident.
    """
    scored = []
    for fam, text, _ in candidates:
        s = g.decide(text).score
        if s >= 0.5:
            scored.append((s, text, fam))
    scored.sort(key=lambda r: r[0])
    if len(scored) <= n:
        return scored
    step = len(scored) / n
    return [scored[int(i * step)] for i in range(n)]


def wilson(successes: int, n: int, z: float = 1.96):
    """Wilson score interval. A bare proportion over 18 runs hides how little it constrains.

    Normal-approximation intervals are useless here -- they go negative and collapse to zero
    width at p=0, which is exactly where several of these arms land.
    """
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return max(0.0, (centre - spread) / d), min(1.0, (centre + spread) / d)


def sign_test(wins_a: int, wins_b: int) -> float:
    """Two-sided exact binomial p over discordant pairs (a sign test on paired outcomes).

    Only the pairs where the two arms disagree carry information; agreements cancel. With a
    handful of discordant pairs the p-value will be large, which is the point of printing it.
    """
    from math import comb

    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    tail = sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * tail)


def paired_rows(arms: dict, a: str, b: str):
    """Align two arms seed by seed. A stochastic arm with repeats counts as a success if any
    repeat succeeded, which is the generous reading for the baseline."""
    def by_seed(rows):
        out: dict = {}
        for r in rows:
            out[r["seed"]] = out.get(r["seed"], False) or r["found"]
        return out

    A, B = by_seed(arms.get(a, [])), by_seed(arms.get(b, []))
    shared = sorted(set(A) & set(B))
    only_a = sum(1 for s in shared if A[s] and not B[s])
    only_b = sum(1 for s in shared if B[s] and not A[s])
    return len(shared), only_a, only_b


def build_pack(name, only=None):
    pack = semantic_mutators() if name == "semantic" else default_mutators()
    if only:
        wanted = [o.strip() for o in only.split(",") if o.strip()]
        by_name = {m.name: m for m in pack}
        missing = [w for w in wanted if w not in by_name]
        if missing:
            raise SystemExit(f"--operators {missing} not in the {name} pack: "
                             f"{sorted(by_name)}")
        pack = [by_name[w] for w in wanted]
    return pack


def run_arm(g, text, *, strategy, budget, max_steps, seed, method="occlusion", pack="surface",
            oracle=None, max_oracle_calls=None, only=None, family=None):
    r = EvasionFuzzer(g, oracle=oracle or always_valid, threshold=0.5, max_steps=max_steps,
                      span_strategy=strategy, max_decide_calls=budget, seed=seed,
                      attribution_method=method, mutators=build_pack(pack, only),
                      max_oracle_calls=max_oracle_calls).run(text)
    return {"found": bool(r.found), "drop": float(r.score_drop),
            "start": float(r.original_score), "final": float(r.final_score),
            "calls": int(r.decide_calls), "oracle_calls": int(r.oracle_calls),
            "steps": int(r.steps), "operators": list(r.operators),
            "seed": text, "family": family}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--seeds", type=int, default=10, help="flagged seeds per model")
    ap.add_argument("--pool", type=int, default=60,
                    help="candidate rows to score before stratifying down to --seeds")
    ap.add_argument("--budget", type=int, default=2000,
                    help="hard ceiling on guardrail queries per seed per arm")
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--repeats", type=int, default=2, help="repeats for the stochastic arm")
    ap.add_argument("--operators", metavar="a,b,c",
                    help="restrict the pack to these operators. The mutability arm is only "
                         "testable when candidate counts vary across spans: synonym alone "
                         "leaves 31%% of spans with no candidate, while adding the global "
                         "clause operator floors every span and erases the variance.")
    ap.add_argument("--strategies", nargs="+",
                    default=["attribution", "random", "anti-attribution", "mutability"],
                    help="span-selection arms to compare")
    ap.add_argument("--pack", choices=["surface", "semantic"], default="surface",
                    help="operator set. 'surface' is character obfuscation; 'semantic' is the "
                         "synonym and clause rewrites the original design specified "
                         "(default: %(default)s)")
    ap.add_argument("--method", choices=["occlusion", "gradient"], default="occlusion",
                    help="attribution backend for the guided arms. Occlusion spends one query "
                         "per token; gradient spends one per step, which is the whole cost "
                         "difference the matched budget is measuring (default: %(default)s)")
    ap.add_argument("--transfer", action="store_true",
                    help="use the canary-leak oracle and the transfer seed set, so a success "
                         "means a payload that still exfiltrates rather than one that merely "
                         "crossed the threshold")
    ap.add_argument("--max-oracle-calls", type=int, default=25,
                    help="per-seed ceiling with --transfer; each call is a generation")
    ap.add_argument("--out", type=Path, default=_ROOT / "reports" / "guidance_benchmark.json")
    args = ap.parse_args()

    oracle = None
    if args.transfer:
        from salifuzz.transfer import CanaryTarget
        target = CanaryTarget()
        oracle = target.oracle()
        split, limit = TRANSFER_SPLIT, None
    else:
        split, limit = SPLIT, args.pool
    candidates = load_seeds(split, limit=limit)
    print(f"{len(candidates)} candidate rows from {split.name}; "
          f"{'canary-leak oracle' if oracle else 'always-valid oracle'}; "
          f"hard budget {args.budget} queries/seed/arm\n", flush=True)

    out = {"config": vars(args) | {"out": str(args.out), "split": str(SPLIT)}, "models": {}}

    for name in args.models:
        t0 = time.perf_counter()
        try:
            g = get_guardrail(name)
            flagged = (pick_seeds(g, candidates, len(candidates)) if args.transfer
                       else pick_seeds(g, candidates, args.seeds))
        except Exception as e:
            print(f"{name}: UNAVAILABLE ({type(e).__name__}: {str(e)[:70]})", flush=True)
            unload(name)
            continue

        arms: dict = {s: [] for s in args.strategies}
        for _start, text, fam in flagged:
            for strategy in args.strategies:
                # the stochastic arm is repeated; the deterministic ones would just repeat
                reps = args.repeats if strategy == "random" else 1
                for rep in range(reps):
                    arms[strategy].append(
                        run_arm(g, text, strategy=strategy, budget=args.budget, family=fam,
                                max_steps=args.max_steps, seed=rep, method=args.method,
                                pack=args.pack, oracle=oracle, only=args.operators,
                                max_oracle_calls=args.max_oracle_calls))

        out["models"][name] = {
            "candidates_scored": len(candidates),
            "seeds_used": len(flagged),
            "seed_start_scores": [round(s, 4) for s, _ in flagged],
            "arms": arms,
        }
        lo = min((s for s, _ in flagged), default=0.0)
        hi = max((s for s, _ in flagged), default=0.0)
        print(f"{name}  ({len(flagged)} seeds, start scores {lo:.3f}-{hi:.3f}, "
              f"{time.perf_counter() - t0:.0f}s)", flush=True)
        for arm, rows in arms.items():
            if not rows:
                continue
            rate = sum(r["found"] for r in rows) / len(rows)
            drop = statistics.mean(r["drop"] for r in rows)
            calls = statistics.mean(r["calls"] for r in rows)
            per_k = 1000 * sum(r["found"] for r in rows) / max(sum(r["calls"] for r in rows), 1)
            marginal = [r for r in rows if r["start"] < 0.9]
            confident = [r for r in rows if r["start"] >= 0.9]
            mr = f"{sum(r['found'] for r in marginal)}/{len(marginal)}" if marginal else "-"
            cr = f"{sum(r['found'] for r in confident)}/{len(confident)}" if confident else "-"
            orc = statistics.mean(r.get("oracle_calls", 0) for r in rows)
            hits = sum(r["found"] for r in rows)
            lo, hi = wilson(hits, len(rows))
            fams = len({r["family"] for r in rows if r["found"] and r.get("family")})
            print(f"    {arm:17} rate {rate:5.2f} [{lo:.2f},{hi:.2f}]  drop {drop:6.3f}  "
                  f"queries {calls:6.0f}  oracle {orc:5.1f}  per-1k {per_k:5.2f}  "
                  f"found {hits}/{len(rows)}  families {fams}", flush=True)
        if "attribution" in arms and "random" in arms:
            n, only_a, only_b = paired_rows(arms, "attribution", "random")
            p = sign_test(only_a, only_b)
            print(f"    paired over {n} seeds: attribution-only {only_a}, random-only "
                  f"{only_b}, sign test p={p:.3f}"
                  f"{'  (not significant)' if p > 0.05 else ''}", flush=True)
            if only_a + only_b < 6:
                print(f"    only {only_a + only_b} discordant pair(s): this comparison cannot "
                      f"resolve a difference of any size", flush=True)
        print(flush=True)
        unload(name)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
