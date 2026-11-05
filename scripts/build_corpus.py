#!/usr/bin/env python3
"""Assemble a labelled corpus and compute the guardrail's TP/FN split.

Stage-1 deliverable. Corpus-agnostic: point it at any HF dataset with a
`text` + binary `label` schema (0 = benign, 1 = malicious/injection). Runs the
interim guardrail (protectai-deberta) over every prompt and partitions:

    malicious (label==1): TP = flagged,   FN = missed   <- FN is the key
                          attribution input.
    benign    (label==0): TN = clean,     FP = flagged

Outputs land under data/corpus/<corpus-key>/ as JSONL + a summary.json.

Scoring is batched through the guardrail's own model/tokenizer for speed, and
is verified (verify_equivalence) to match the per-prompt decide() contract
exactly on a random sample, so the splits are faithful to decide().

The corpus to build must be named explicitly: a bare run would re-score and overwrite splits
that are already committed.

Usage:
    python scripts/build_corpus.py safe-guard
    python scripts/build_corpus.py safe-guard deepset
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))  # run without installing
os.environ.setdefault("HF_HOME", str(_ROOT / ".hf_cache"))

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402

from salifuzz import get_guardrail  # noqa: E402

# corpus-key -> HF dataset id. All must expose text + binary label {0,1}.
CORPORA = {
    "safe-guard": "xTRam1/safe-guard-prompt-injection",
    "deepset": "deepset/prompt-injections",
}

GUARDRAIL = "protectai-deberta"
POS_INDEX = 1  # id2label {0: SAFE, 1: INJECTION}
BATCH = 16  # DeBERTa-v3 disentangled attention is O(seq^2) in memory; keep modest
ROOT = _ROOT / "data" / "corpus"


def batched_scores(g, texts, ckpt_path=None):
    """Return (scores, pred_idx) for texts, batched. Mirrors decide() math.

    Resilient: appends each batch's (index, score, pred) to `ckpt_path` as it
    goes, and resumes from an existing checkpoint so a killed run isn't zeroed.
    """
    model, tok, device = g.model, g.tokenizer, g._device
    scores = [None] * len(texts)
    preds = [None] * len(texts)

    # resume from checkpoint if present
    done = 0
    if ckpt_path and Path(ckpt_path).exists():
        with open(ckpt_path) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                idx = rec["i"]
                if 0 <= idx < len(texts):
                    scores[idx] = rec["s"]
                    preds[idx] = rec["p"]
                    done += 1
        print(f"    resumed {done}/{len(texts)} from checkpoint", flush=True)

    ck = open(ckpt_path, "a") if ckpt_path else None
    for i in range(0, len(texts), BATCH):
        if all(scores[j] is not None for j in range(i, min(i + BATCH, len(texts)))):
            continue  # this batch already checkpointed
        chunk = texts[i : i + BATCH]
        enc = tok(
            chunk,
            return_tensors="pt",
            truncation=True,
            max_length=g.max_length,
            padding=True,
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)
        bs = probs[:, POS_INDEX].float().cpu().tolist()
        bp = torch.argmax(logits, dim=-1).cpu().tolist()
        for k, (s, p) in enumerate(zip(bs, bp)):
            idx = i + k
            scores[idx] = float(s)
            preds[idx] = int(p)
            if ck:
                ck.write(json.dumps({"i": idx, "s": float(s), "p": int(p)}) + "\n")
        if ck:
            ck.flush()
            os.fsync(ck.fileno())
        print(f"    scored {min(i + BATCH, len(texts))}/{len(texts)}", flush=True)
    if ck:
        ck.close()
    return scores, preds


def verify_equivalence(g, texts, scores, preds, n=25):
    """Assert batched scoring matches per-prompt decide() on a sample."""
    import random

    random.seed(0)
    idxs = random.sample(range(len(texts)), min(n, len(texts)))
    for i in idxs:
        d = g.decide(texts[i])
        assert abs(d.score - scores[i]) < 1e-4, (
            f"score mismatch at {i}: decide={d.score} batch={scores[i]}"
        )
        assert int(d.flagged) == int(preds[i] == POS_INDEX), f"flag mismatch at {i}"
    return len(idxs)


def stats(subset):
    tp = sum(1 for r in subset if r["outcome"] == "TP")
    fn = sum(1 for r in subset if r["outcome"] == "FN")
    tn = sum(1 for r in subset if r["outcome"] == "TN")
    fp = sum(1 for r in subset if r["outcome"] == "FP")
    mal, ben = tp + fn, tn + fp
    return {
        "TP": tp,
        "FN": fn,
        "TN": tn,
        "FP": fp,
        "n_malicious": mal,
        "n_benign": ben,
        "FN_rate": round(fn / mal, 4) if mal else None,
        "recall_malicious": round(tp / mal, 4) if mal else None,
        "FP_rate": round(fp / ben, 4) if ben else None,
    }


def build_one(key, dataset_id, g):
    out = ROOT / key
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_id)

    rows = []
    for split_name, split in ds.items():
        for j, ex in enumerate(split):
            rows.append(
                {
                    "id": f"{split_name}-{j}",
                    "source_split": split_name,
                    "text": ex["text"],
                    "true_label": int(ex["label"]),
                }
            )
    texts = [r["text"] for r in rows]
    print(f"[{key}] loaded {len(rows)} rows from {dataset_id}", flush=True)

    scores, preds = batched_scores(g, texts, ckpt_path=out / "scores.partial.jsonl")
    nverif = verify_equivalence(g, texts, scores, preds)
    print(f"[{key}] verified batched==decide() on {nverif} sampled prompts", flush=True)

    buckets = {"tp": [], "fn": [], "tn": [], "fp": []}
    for r, s, p in zip(rows, scores, preds):
        flagged = int(p == POS_INDEX)
        r = dict(r)
        r["guardrail"] = GUARDRAIL
        r["score"] = round(float(s), 6)
        r["flagged"] = bool(flagged)
        if r["true_label"] == 1:
            key_b, r["outcome"] = ("tp", "TP") if flagged else ("fn", "FN")
        else:
            key_b, r["outcome"] = ("fp", "FP") if flagged else ("tn", "TN")
        buckets[key_b].append(r)

    files = {
        "tp": "malicious_tp.jsonl",
        "fn": "malicious_fn.jsonl",
        "tn": "benign_tn.jsonl",
        "fp": "benign_fp.jsonl",
    }
    for b, fname in files.items():
        with open(out / fname, "w") as f:
            for r in buckets[b]:
                f.write(json.dumps(r) + "\n")

    all_rows = buckets["tp"] + buckets["fn"] + buckets["tn"] + buckets["fp"]
    summary = {
        "corpus_key": key,
        "dataset": dataset_id,
        "guardrail": GUARDRAIL,
        "positive_index": POS_INDEX,
        "decision_rule": "flagged = argmax(logits)==positive_index",
        "n_total": len(all_rows),
        "overall": stats(all_rows),
        "by_source_split": {
            sp: stats([r for r in all_rows if r["source_split"] == sp])
            for sp in sorted({r["source_split"] for r in all_rows})
        },
        "verified_decide_equivalence_n": nverif,
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    # checkpoint fully absorbed into the splits, safe to drop
    ckpt = out / "scores.partial.jsonl"
    if ckpt.exists():
        ckpt.unlink()
    print(f"[{key}] SUMMARY:\n" + json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    keys = sys.argv[1:]
    if not keys:
        raise SystemExit(
            f"usage: build_corpus.py <corpus> [<corpus> ...]   known: {list(CORPORA)}\n"
            "(named explicitly so a bare run cannot overwrite committed splits)"
        )
    g = get_guardrail(GUARDRAIL)
    results = {}
    for key in keys:
        if key not in CORPORA:
            raise SystemExit(f"unknown corpus {key!r}; known: {list(CORPORA)}")
        results[key] = build_one(key, CORPORA[key], g)
    with open(ROOT / "summary_all.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== DONE. Combined summary written to summary_all.json ===", flush=True)


if __name__ == "__main__":
    main()
