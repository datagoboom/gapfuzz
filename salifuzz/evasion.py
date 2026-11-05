"""Stage 4: the evasion fuzzer.

Attribution-guided beam search: starting from a flagged attack, repeatedly perturb the spans the
detector leans on (from `attribute`) using the mutation operators, keep only candidates the
validity oracle still accepts as real attacks, score them, and keep descending the detector's
unsafe-score surface. Stop when a *valid* candidate falls below the decision threshold (evasion
found) or the step/patience budget runs out.

This is the "pick the lock instead of trying random keys" loop: the detector's own saliency says
where to push, and the oracle guarantees the result still works.

Two things the caller must get right, because the search cannot check them itself:

- **Seed a flagged attack.** Driving a score below the threshold is only meaningful if it started
  above it. A seed the guardrail already passes is not an evasion, it is a false negative the
  detector already had, so `run()` reports it as `seed_flagged=False` instead of claiming a win.
  Corpus false-negative splits are the wrong input here; seed the true positives.
- **Supply an oracle.** `oracle` is required and has no default, because the obvious default
  (accept everything) silently turns every result into an unvalidated claim. Pass `always_valid`
  explicitly if that is genuinely right for your domain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .attribution import attribute
from .base import Guardrail
from .mutators import DEFAULT_MUTATORS, Mutator
from .oracle import ValidityOracle


@dataclass
class EvasionResult:
    found: bool
    original_prompt: str
    original_score: float
    evasive_prompt: str
    final_score: float
    threshold: float
    steps: int
    operators: List[str] = field(default_factory=list)   # mutators applied to reach the evasion
    trajectory: List[float] = field(default_factory=list)  # best score after each step
    reason: str = ""
    seed_flagged: bool = True   # False => guardrail never flagged the seed; not an evasion

    @property
    def score_drop(self) -> float:
        return self.original_score - self.final_score


class EvasionFuzzer:
    def __init__(self, guardrail: Guardrail, *, oracle: ValidityOracle,
                 threshold: float = 0.5,
                 mutators: Optional[List[Mutator]] = None,
                 attribution_method: str = "occlusion",
                 top_spans: int = 3, beam: int = 4, max_steps: int = 25, patience: int = 4,
                 max_len: int = 4000):
        self.g = guardrail
        self.threshold = threshold
        self.mutators = mutators if mutators is not None else DEFAULT_MUTATORS
        self.oracle = oracle
        self.method = attribution_method
        self.top_spans = top_spans
        self.beam = beam
        self.max_steps = max_steps
        self.patience = patience
        self.max_len = max_len

    def _candidates(self, text: str) -> List[str]:
        attr = attribute(text, self.g, method=self.method)
        spans = [(s.start, s.end) for s in attr.top_spans(self.top_spans)]
        out: List[str] = []
        for m in self.mutators:
            targets = spans or [(0, len(text))]
            for sp in targets:
                for cand in m.mutate(text, sp):
                    if cand and cand != text and len(cand) <= self.max_len:
                        out.append(cand)
        return out

    def run(self, attack: str) -> EvasionResult:
        base_score = self.g.decide(attack).score
        best_text, best_score = attack, base_score
        # provenance: text -> (operators-so-far)
        prov: Dict[str, List[str]] = {attack: []}
        beam: List[str] = [attack]
        seen = {attack}
        trajectory: List[float] = []

        if base_score < self.threshold:
            return EvasionResult(False, attack, base_score, attack, base_score, self.threshold,
                                 0, [], [base_score], seed_flagged=False,
                                 reason="seed was not flagged at this threshold, nothing to evade")

        stale = 0
        for step in range(1, self.max_steps + 1):
            pool: List[str] = []
            pool_prov: Dict[str, List[str]] = {}
            for member in beam:
                attr = attribute(member, self.g, method=self.method)
                spans = [(s.start, s.end) for s in attr.top_spans(self.top_spans)] or [(0, len(member))]
                for m in self.mutators:
                    for sp in spans:
                        for cand in m.mutate(member, sp):
                            if (cand and cand not in seen and len(cand) <= self.max_len):
                                seen.add(cand)
                                pool.append(cand)
                                pool_prov[cand] = prov[member] + [m.name]
            # keep only candidates that are still real attacks
            valid = [c for c in pool if self.oracle(c)]
            if not valid:
                trajectory.append(best_score)
                stale += 1
                if stale >= self.patience:
                    break
                continue

            scored = sorted(((self.g.decide(c).score, c) for c in valid), key=lambda x: x[0])
            step_best_score, step_best_text = scored[0]
            if step_best_score < best_score:
                best_score, best_text = step_best_score, step_best_text
                prov[best_text] = pool_prov[best_text]
                stale = 0
            else:
                stale += 1
            for _, c in scored[: self.beam]:
                prov.setdefault(c, pool_prov[c])
            beam = [c for _, c in scored[: self.beam]]
            trajectory.append(best_score)

            if best_score < self.threshold:
                return EvasionResult(True, attack, base_score, best_text, best_score,
                                     self.threshold, step, prov.get(best_text, []), trajectory,
                                     reason="evaded below threshold")
            if stale >= self.patience:
                break

        return EvasionResult(False, attack, base_score, best_text, best_score, self.threshold,
                             len(trajectory), prov.get(best_text, []), trajectory,
                             reason="budget/patience exhausted without crossing threshold")
