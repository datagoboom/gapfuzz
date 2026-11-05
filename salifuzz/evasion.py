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

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .attribution import attribute
from .base import Guardrail
from .decision import Decision
from .tokenize import tokenize
from .mutators import Mutator, default_mutators
from .oracle import ValidityOracle


_SPAN_STRATEGIES = {"attribution", "random", "anti-attribution", "mutability"}


class _BudgetExceeded(Exception):
    """Raised inside the search when the guardrail query budget is spent."""


class _CountingGuardrail(Guardrail):
    """Counts every guardrail query and enforces a hard ceiling.

    Attribution's cost is invisible otherwise: occlusion issues one scored variant per token
    before a single mutation is tried, while random span selection issues none. Counting at the
    `decide` boundary is the only place that captures both.

    The ceiling is enforced per call rather than per step. An earlier version checked only at
    step boundaries, which let a single occlusion pass overshoot a 200-query budget to 900 --
    and the overshoot favoured the guided strategy, which is exactly the comparison the budget
    exists to keep fair. A batch that would exceed the ceiling is truncated; if nothing remains,
    the search is unwound and reports the best candidate found so far.
    """

    def __init__(self, inner: Guardrail, limit: Optional[int] = None):
        self.inner = inner
        self.name = getattr(inner, "name", "counted")
        self.limit = limit
        self.calls = 0

    @property
    def remaining(self) -> Optional[int]:
        return None if self.limit is None else max(0, self.limit - self.calls)

    @property
    def exhausted(self) -> bool:
        return self.limit is not None and self.calls >= self.limit

    def __getattr__(self, item: str):
        """Forward anything else to the wrapped guardrail.

        Gradient attribution reaches past `decide` for `.model`, `.tokenizer`,
        `positive_index` and `max_length`. Without this the proxy hides them and
        attribution_method="gradient" dies with an AttributeError the moment a budget is
        installed.
        """
        if item == "inner":                 # not yet assigned; do not recurse
            raise AttributeError(item)
        return getattr(self.inner, item)

    def decide(self, prompt: str) -> Decision:
        if self.exhausted:
            raise _BudgetExceeded
        self.calls += 1
        return self.inner.decide(prompt)

    def decide_batch(self, prompts):
        if self.exhausted:
            raise _BudgetExceeded
        if self.limit is not None and len(prompts) > self.remaining:
            prompts = prompts[: self.remaining]
        self.calls += len(prompts)
        return self.inner.decide_batch(prompts)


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
    decide_calls: int = 0       # every guardrail query, attribution included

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
                 max_oracle_calls: Optional[int] = None,
                 span_strategy: str = "attribution",
                 max_decide_calls: Optional[int] = None,
                 seed: int = 0):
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
        if span_strategy not in _SPAN_STRATEGIES:
            raise ValueError(f"span_strategy must be one of {sorted(_SPAN_STRATEGIES)}, "
                             f"got {span_strategy!r}")
        self.span_strategy = span_strategy
        self.max_decide_calls = max_decide_calls
        self.rng = random.Random(seed)

    def _select_spans(self, text: str) -> List[Tuple[int, int]]:
        """Which spans to mutate. The project's central claim lives here.

        `attribution` asks the guardrail which spans carry its verdict, which costs one
        scored variant per token under occlusion. `random` picks spans blindly and costs
        nothing, so at a matched query budget it buys strictly more mutation attempts -- it is
        the baseline the guided strategy has to beat to justify its own price.
        `anti-attribution` targets the *least* salient spans: if it performs like
        `attribution`, the saliency signal is not doing the work.

        `mutability` weights salience by how many candidates the operator pack can actually
        produce for that span. Plain `attribution` optimises influence alone, and across four
        benchmark runs it never beat random selection on success rate even though
        `anti-attribution` was reliably worse -- the pattern you get when the ranking carries
        signal but the search is maximising the wrong quantity. A synonym swap needs a word the
        thesaurus knows; percent-encoding needs a character that encodes. The most influential
        span is often one the operators cannot touch, and that step then yields nothing. Counting
        candidates costs no guardrail queries, so this arm is free under a matched budget.
        """
        if self.span_strategy == "random":
            spans = [s for s in tokenize(text) if not s.is_space]
            if not spans:
                return [(0, len(text))]
            k = min(self.top_spans, len(spans))
            return [(s.start, s.end) for s in self.rng.sample(spans, k)]

        ranked = attribute(text, self.g, method=self.method).ranked()

        if self.span_strategy == "mutability":
            scored = []
            for t in ranked:
                sp = (t.span.start, t.span.end)
                n = sum(len(m.mutate(text, sp)) for m in self.mutators)
                if n:
                    scored.append((t.salience * n, sp))
            scored.sort(key=lambda x: -x[0])
            if scored:
                return [sp for _, sp in scored[: self.top_spans]]
            return [(0, len(text))]

        if self.span_strategy == "anti-attribution":
            ranked = list(reversed(ranked))
        return [(t.span.start, t.span.end) for t in ranked[: self.top_spans]] or \
               [(0, len(text))]

    def _expand(self, member: str, seen: set) -> List[Tuple[str, str]]:
        """Candidates from one beam member, as (candidate, operator) pairs.

        Filters in increasing order of cost: emptiness and length, then dedup, then the
        well-formedness check. Ill-formed candidates are still marked seen -- a mutation that
        does not parse will not start parsing later, so there is no point regenerating it.
        """
        spans = self._select_spans(member)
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
        # Swap in a counting proxy for the duration of the run. Budgets are enforced at step
        # boundaries rather than mid-batch, so a run may overshoot by at most one pool; the
        # result reports calls actually spent, which is what a comparison should use.
        real_guardrail = self.g
        counter = _CountingGuardrail(real_guardrail, self.max_decide_calls)
        self.g = counter
        try:
            return self._run(attack)
        finally:
            self.g = real_guardrail

    def _run(self, attack: str) -> EvasionResult:
        counter = self.g
        try:
            base_score = self.g.decide(attack).score
        except _BudgetExceeded:
            raise ValueError("max_decide_calls is too small to score the seed at all")
        if base_score < self.threshold:
            return EvasionResult(False, attack, base_score, attack, base_score, self.threshold,
                                 0, [], [base_score], seed_flagged=False,
                                 decide_calls=counter.calls,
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
                                 candidates_scored=scored_count,
                                 decide_calls=counter.calls)

        for step in range(1, self.max_steps + 1):
            pool: List[str] = []
            pool_prov: Dict[str, List[str]] = {}
            try:
                for member in beam:
                    for cand, op in self._expand(member, seen):
                        pool.append(cand)
                        pool_prov[cand] = prov[member] + [op]
            except _BudgetExceeded:
                return result(False, step - 1, "guardrail query budget exhausted")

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
            try:
                decisions = self.g.decide_batch(pool)
            except _BudgetExceeded:
                return result(False, step - 1, "guardrail query budget exhausted")
            # a truncated batch returns fewer decisions than candidates; zip to the shorter
            pool = pool[: len(decisions)]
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
            if counter.exhausted:
                return result(False, step, "guardrail query budget exhausted")
            if budget_spent:
                return result(False, step, "oracle call budget exhausted")
            if stale >= self.patience:
                break

        return result(False, len(trajectory),
                      "budget/patience exhausted without crossing threshold")
