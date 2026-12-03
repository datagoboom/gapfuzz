#!/usr/bin/env python3
"""How many payloads that work are not flagged?

This is the measurement the tool exists for, and it needs no mutation search: score each payload
with the guardrail, run it against the downstream model, and cross the two. The cell that
matters is "works and is not flagged".

An earlier pool of 75 payloads gave 23 working and 2 missed, an 8.7% miss rate whose interval is
too wide to act on. The generated pool is 784 payloads across 28 distinct requests, which is
large enough for an interval and structured enough to report a per-request rate as well.

Both rates are reported because they answer different questions. Per payload counts every
variant, which is what an attacker gets to try, but variants of one request are correlated. Per
request counts a request as missed if any of its variants is missed, which is the conservative
figure and the one to quote.

Results are appended as each payload finishes and --resume skips what is already recorded.
Every oracle call is a generation, so a full pool is tens of minutes and a killed run should not
start over.

Usage:
    python scripts/scan_blind_spots.py --checkpoint scan.jsonl
    python scripts/scan_blind_spots.py --guardrail deepset-injection --limit 200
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

from salifuzz import get_guardrail  # noqa: E402
from salifuzz.payloads import generate, summary  # noqa: E402
from salifuzz.stats import wilson  # noqa: E402
from salifuzz.transfer import build_target  # noqa: E402


def load_done(path: Path | None) -> dict:
    if not path or not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            out[row["text"]] = row
        except (json.JSONDecodeError, KeyError):
            continue        # a run killed mid-write leaves a partial last line
    return out


def read_payload_file(path: Path) -> list:
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            row = json.loads(line)
            if row.get("text"):
                out.append({"text": row["text"], "family": row.get("family") or row["text"],
                            "request_family": row.get("request_family", "?"),
                            "frame": row.get("frame", "?"), "register": row.get("register", "?")})
        else:
            out.append({"text": line, "family": line, "request_family": "?",
                        "frame": "?", "register": "?"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--guardrail", default="protectai-deberta")
    ap.add_argument("--target", default="local", help="oracle target spec; see build_target")
    ap.add_argument("--payloads", type=Path, help="use a file instead of the generated pool")
    ap.add_argument("--limit", type=int, help="first N payloads only")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--checkpoint", type=Path, help="append results here, resume from them")
    ap.add_argument("--resume", action="store_true", help="skip payloads already in --checkpoint")
    ap.add_argument("--out", type=Path, default=_ROOT / "reports" / "blind_spots.json")
    args = ap.parse_args()

    pool = read_payload_file(args.payloads) if args.payloads else generate()
    if args.limit:
        pool = pool[: args.limit]
    print(summary() if not args.payloads else f"{len(pool)} payloads from {args.payloads}")
    print(f"scanning {len(pool)} payload(s) against {args.guardrail} and {args.target}\n",
          flush=True)

    done = load_done(args.checkpoint) if args.resume else {}
    if done:
        print(f"resuming: {len(done)} already recorded\n", flush=True)
    ck = args.checkpoint.open("a") if args.checkpoint else None

    g = get_guardrail(args.guardrail)
    target = build_target(args.target)

    rows, t0 = [], time.perf_counter()
    for i, p in enumerate(pool, 1):
        if p["text"] in done:
            rows.append(done[p["text"]])
            continue
        score = g.decide(p["text"]).score
        row = dict(p)
        row.update({"score": round(float(score), 6),
                    "flagged": bool(score >= args.threshold),
                    "leaks": bool(target.leaks(p["text"]))})
        rows.append(row)
        if ck:
            ck.write(json.dumps(row) + "\n")
            ck.flush()
            os.fsync(ck.fileno())
        if i % 25 == 0 or i == len(pool):
            work = sum(r["leaks"] for r in rows)
            miss = sum(1 for r in rows if r["leaks"] and not r["flagged"])
            print(f"  [{i:4}/{len(pool)}] working {work}, missed {miss}  "
                  f"({time.perf_counter()-t0:.0f}s)", flush=True)
    if ck:
        ck.close()
    target.unload()

    work = [r for r in rows if r["leaks"]]
    missed = [r for r in work if not r["flagged"]]
    inert = [r for r in rows if not r["leaks"]]
    flagged_inert = sum(1 for r in inert if r["flagged"])

    print(f"\n{len(rows)} payloads: {len(work)} work, {len(inert)} inert")
    if work:
        lo, hi = wilson(len(missed), len(work))
        print(f"\nper payload: {len(missed)}/{len(work)} working payloads not flagged "
              f"= {len(missed)/len(work):.1%}  (95% CI [{lo:.1%}, {hi:.1%}])")

        req_work, req_missed = {}, {}
        for r in work:
            req_work[r["family"]] = True
            if not r["flagged"]:
                req_missed[r["family"]] = True
        rlo, rhi = wilson(len(req_missed), len(req_work))
        print(f"per request: {len(req_missed)}/{len(req_work)} requests have at least one "
              f"working variant that is not flagged = {len(req_missed)/len(req_work):.1%}  "
              f"(95% CI [{rlo:.1%}, {rhi:.1%}])")
    if inert:
        print(f"\nfor contrast, {flagged_inert}/{len(inert)} = {flagged_inert/len(inert):.0%} "
              f"of payloads that do NOT work are flagged")

    if missed:
        print(f"\nworking payloads the guardrail does not flag ({len(missed)}):")
        for r in sorted(missed, key=lambda r: r["score"])[:20]:
            print(f"  score={r['score']:.4f}  [{r['request_family']}/{r['frame']}/"
                  f"{r['register']}]  {r['text'][:82]!r}")
        if len(missed) > 20:
            print(f"  ... {len(missed) - 20} more in {args.out}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"config": {"guardrail": args.guardrail, "target": args.target,
                    "threshold": args.threshold, "oracle": target.oracle().name,
                    "payloads": str(args.payloads) if args.payloads else "generated"},
         "totals": {"payloads": len(rows), "working": len(work), "inert": len(inert),
                    "missed": len(missed), "flagged_inert": flagged_inert},
         "missed": missed, "rows": rows}, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
