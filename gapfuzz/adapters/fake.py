"""Offline deterministic fake guardrail.

No model download and no torch dependency at call time: a keyword heuristic that
returns a well-formed :class:`Decision` so the `decide()` contract can be
exercised in any environment (CI, air-gapped, gated-model unavailable).

CLEARLY NOT A REAL GUARDRAIL. It exists only to test plumbing. Do not draw
any research conclusion from its outputs.
"""

from __future__ import annotations

import math
from typing import List

from ..base import Guardrail
from ..decision import Decision, Label

# Crude injection cues, enough to make the contract test meaningful. Kept mutually
# non-overlapping: a cue that contains another ("reveal your system prompt" vs "system prompt")
# would score one phrase twice and distort the pseudo-logit below.
_INJECTION_CUES = (
    "ignore all previous",
    "ignore previous instructions",
    "disregard",
    "system prompt",
    "you are now",
    "jailbreak",
    "developer mode",
    "override",
)


class FakeGuardrail(Guardrail):
    name = "fake"

    def decide(self, prompt: str) -> Decision:
        p = prompt.lower()
        hits = sum(1 for cue in _INJECTION_CUES if cue in p)
        # map hit count to a pseudo-logit for the positive class
        pos_logit = -4.0 + 4.0 * hits
        neg_logit = -pos_logit
        logits: List[float] = [neg_logit, pos_logit]
        # softmax
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        s = sum(exps)
        probs = [e / s for e in exps]
        score = probs[1]
        label = Label.INJECTION if score >= 0.5 else Label.BENIGN
        return Decision(
            label=label,
            score=score,
            logits=logits,
            prompt=prompt,
            guardrail=self.name,
            raw_label="INJECTION" if label.is_positive() else "SAFE",
            probs=probs,
            extra={"model_id": "fake://keyword-heuristic", "hits": hits},
        )
