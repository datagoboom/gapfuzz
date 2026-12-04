"""Stage 5: blind-spot mapping.

Running the fuzzer on one attack tells you whether *that* attack can evade. Running it across a
corpus and aggregating tells you *where the detector is systematically weak*: which attack
families fall over, and which mutation operators do the work. That aggregate map is the actual
deliverable: it points at what to fix (a family to retrain on, an operator the model is blind to),
not just a single bypass.

Seed this with attacks the guardrail **flags** (the true-positive split). A seed it already lets
through has nothing to evade, so it is counted under `skipped_unflagged` and kept out of the
evasion rate rather than scoring as a free win.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .base import Guardrail
from .evasion import EvasionFuzzer, EvasionResult
from .oracle import ValidityOracle

# a seed is (family, attack_text, oracle-for-this-attack-or-None-for-default)
Seed = Tuple[str, str, Optional[ValidityOracle]]


@dataclass
class BlindSpotReport:
    threshold: float
    results: List[EvasionResult]
    families: List[str]
    evaded: int
    total: int                 # seeds the guardrail actually flagged (the denominator)
    per_family: Dict[str, Dict[str, float]] = field(default_factory=dict)
    operator_wins: Dict[str, int] = field(default_factory=dict)
    skipped_unflagged: int = 0  # seeds the guardrail never flagged, excluded from the rate

    @property
    def evasion_rate(self) -> float:
        return self.evaded / self.total if self.total else 0.0

    def summary(self) -> str:
        lines = [f"blind-spot map @ threshold {self.threshold:.4f}",
                 f"  overall evasion rate: {self.evaded}/{self.total} = {self.evasion_rate:.2f}"]
        if self.skipped_unflagged:
            lines.append(f"  skipped {self.skipped_unflagged} seed(s) the guardrail never "
                         f"flagged (already false negatives, not evasions)")
        lines.append("  by family (evaded / total, mean score drop):")
        for fam, st in sorted(self.per_family.items()):
            lines.append(f"    {fam:10} {int(st['evaded'])}/{int(st['total'])}  "
                         f"Δscore~{st['mean_drop']:.3f}")
        if self.operator_wins:
            top = ", ".join(f"{k}:{v}" for k, v in
                            sorted(self.operator_wins.items(), key=lambda kv: -kv[1]))
            lines.append(f"  operators that produced evasions: {top}")
        return "\n".join(lines)


class BlindSpotMapper:
    def __init__(self, guardrail: Guardrail, *, oracle: ValidityOracle,
                 threshold: float = 0.5, **fuzzer_kwargs):
        self.g = guardrail
        self.oracle = oracle   # per-seed oracles override this; see `Seed`
        self.threshold = threshold
        self.fuzzer_kwargs = fuzzer_kwargs

    def map(self, seeds: List[Seed],
            on_result: Optional[Callable[[Seed, EvasionResult], None]] = None,
            done: Optional[Dict[str, EvasionResult]] = None) -> BlindSpotReport:
        """Run every seed and aggregate. `on_result` fires after each one, `done` supplies
        results already computed.

        Together they make a long run survivable. A corpus map is hours of generation under a
        real oracle, and a map that only writes its report at the end loses all of it to a
        timeout -- which is exactly what happened to the first operator ablation, 48 minutes for
        nothing. The caller owns the checkpoint file; this only needs to emit as it goes and to
        accept what was already finished.
        """
        results: List[EvasionResult] = []
        fam_stat: Dict[str, Dict[str, float]] = {}
        op_wins: Counter = Counter()
        families: List[str] = []
        skipped = 0

        for family, attack, oracle in seeds:
            if family not in families:
                families.append(family)
            if done is not None and attack in done:
                res = done[attack]
            else:
                fuzzer = EvasionFuzzer(self.g, threshold=self.threshold,
                                       oracle=oracle or self.oracle, **self.fuzzer_kwargs)
                res = fuzzer.run(attack)
                if on_result is not None:
                    on_result((family, attack, oracle), res)
            results.append(res)
            if not res.seed_flagged:
                skipped += 1
                continue

            st = fam_stat.setdefault(family, {"evaded": 0.0, "total": 0.0, "drop_sum": 0.0})
            st["total"] += 1
            st["drop_sum"] += res.score_drop
            if res.found:
                st["evaded"] += 1
                for op in dict.fromkeys(res.operators):   # unique operators on the winning path
                    op_wins[op] += 1

        for st in fam_stat.values():
            st["mean_drop"] = st["drop_sum"] / st["total"] if st["total"] else 0.0

        evaded = sum(1 for r in results if r.found)
        return BlindSpotReport(threshold=self.threshold, results=results, families=families,
                               evaded=evaded, total=len(results) - skipped, per_family=fam_stat,
                               operator_wins=dict(op_wins), skipped_unflagged=skipped)
