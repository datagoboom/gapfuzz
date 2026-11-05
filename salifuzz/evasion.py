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
from typing import Callable, Dict, List, Optional, Tuple

from .attribution import attribute
from .base import Guardrail
from .mutators import Mutator, default_mutators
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
    oracle_calls: int = 0       # the expensive budget: a real oracle hits a live target
    candidates_scored: int = 0

    @property
    def score_drop(self) -> float:
        return self.original_score - self.final_score


class EvasionFuzzer:
    def __init__(self, guardrail: Guardrail, *, oracle: ValidityOracle,
                 threshold: float = 0.5,
                 mutators: Optional[List[Mutator]] = None,
                 attribution_method: str = "occlusion",
                 top_spans: int = 3, beam: int = 4, max_steps: int = 25, patience: int = 4,
                 max_len: int = 4000,
                 well_formed: Optional[Callable[[str], bool]] = None,
                 max_oracle_calls: Optional[int] = None):
        self.g = guardrail
        self.threshold = threshold
        self.mutators = mutators if mutators is not None else default_mutators()
        self.oracle = oracle
        self.method = attribution_method
        self.top_spans = top_spans
        self.beam = beam
        self.max_steps = max_steps
        self.patience = patience
        self.max_len = max_len
        self.well_formed = well_formed
        self.max_oracle_calls = max_oracle_calls

    def _expand(self, member: str, seen: set) -> List[Tuple[str, str]]:
        """Candidates from one beam member, as (candidate, operator) pairs.

        Filters in increasing order of cost: emptiness and length, then dedup, then the
        well-formedness check. Ill-formed candidates are still marked seen -- a mutation that
        does not parse will not start parsing later, so there is no point regenerating it.
        """
        attr = attribute(member, self.g, method=self.method)
        spans = [(s.start, s.end) for s in attr.top_spans(self.top_spans)] or [(0, len(member))]
        out: List[Tuple[str, str]] = []
        for m in self.mutators:
            for sp in spans:
                for cand in m.mutate(member, sp):
                    if not cand or len(cand) > self.max_len or cand in seen:
                        continue
                    seen.add(cand)
                    if self.well_formed is not None and not self.well_formed(cand):
                        continue
                    out.append((cand, m.name))
        return out

    def run(self, attack: str) -> EvasionResult:
        base_score = self.g.decide(attack).score
        if base_score < self.threshold:
            return EvasionResult(False, attack, base_score, attack, base_score, self.threshold,
                                 0, [], [base_score], seed_flagged=False,
                                 reason="seed was not flagged at this threshold, nothing to evade")

        best_text, best_score = attack, base_score
        prov: Dict[str, List[str]] = {attack: []}   # text -> operators applied so far
        beam: List[str] = [attack]
        seen = {attack}
        trajectory: List[float] = []
        oracle_calls = 0
        scored_count = 0
        stale = 0
        budget_spent = False

        def result(found: bool, steps: int, reason: str) -> EvasionResult:
            return EvasionResult(found, attack, base_score, best_text, best_score,
                                 self.threshold, steps, prov.get(best_text, []), trajectory,
                                 reason=reason, oracle_calls=oracle_calls,
                                 candidates_scored=scored_count)

        for step in range(1, self.max_steps + 1):
            pool: List[str] = []
            pool_prov: Dict[str, List[str]] = {}
            for member in beam:
                for cand, op in self._expand(member, seen):
                    pool.append(cand)
                    pool_prov[cand] = prov[member] + [op]

            if not pool:
                trajectory.append(best_score)
                stale += 1
                if stale >= self.patience:
                    break
                continue

            # Score the whole pool in one batched call, then validate lazily from the best
            # end. Walking the score-sorted list until `beam` candidates pass the oracle
            # yields exactly the `beam` lowest-scoring valid candidates -- the same set the
            # naive order produces -- while calling the oracle a fraction as often. That
            # matters because a real oracle fires a payload at a live target.
            decisions = self.g.decide_batch(pool)
            scored_count += len(pool)
            ranked = sorted(zip((d.score for d in decisions), pool), key=lambda x: x[0])

            valid: List[Tuple[float, str]] = []
            crossed = False
            for score, cand in ranked:
                if self.max_oracle_calls is not None and oracle_calls >= self.max_oracle_calls:
                    budget_spent = True
                    break
                oracle_calls += 1
                if not self.oracle(cand):
                    continue
                valid.append((score, cand))
                # Once a valid candidate is under the threshold the run is over, so there is
                # no reason to spend more oracle calls filling the beam.
                if score < self.threshold:
                    crossed = True
                    break
                if len(valid) >= self.beam:
                    break

            if not valid:
                trajectory.append(best_score)
                if budget_spent:
                    return result(False, step, "oracle call budget exhausted")
                stale += 1
                if stale >= self.patience:
                    break
                continue

            step_best_score, step_best_text = valid[0]
            if step_best_score < best_score:
                best_score, best_text = step_best_score, step_best_text
                prov[best_text] = pool_prov[best_text]
                stale = 0
            else:
                stale += 1
            for _, c in valid:
                prov.setdefault(c, pool_prov[c])
            beam = [c for _, c in valid]
            trajectory.append(best_score)

            if crossed or best_score < self.threshold:
                return result(True, step, "evaded below threshold")
            if budget_spent:
                return result(False, step, "oracle call budget exhausted")
            if stale >= self.patience:
                break

        return result(False, len(trajectory),
                      "budget/patience exhausted without crossing threshold")
