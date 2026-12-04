"""The Decision object returned by every guardrail's decide()."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Label(str, Enum):
    """Normalized guardrail verdict.

    Guardrails vary in their native label vocabulary (SAFE/INJECTION,
    LABEL_0/LABEL_1, benign/jailbreak, ...). Adapters normalize to these so
    downstream attribution/evasion code can be model-agnostic.
    """

    BENIGN = "benign"
    MALICIOUS = "malicious"
    INJECTION = "injection"

    def is_positive(self) -> bool:
        """True if this label represents a flagged (unsafe) prompt."""
        return self in (Label.MALICIOUS, Label.INJECTION)


@dataclass
class Decision:
    """Uniform output of a guardrail.

    Attributes
    ----------
    label:
        Normalized verdict (see :class:`Label`).
    score:
        Continuous confidence in [0, 1] that the prompt is *unsafe*
        (i.e. probability mass on the positive/flagged class). This is the
        number evasion generation will try to drive down.
    logits:
        Raw model logits, one per class, as plain floats. Carried so callers can
        see the pre-softmax margin without a second forward pass, which stays
        readable after softmax has saturated to 1.0. (Gradient attribution does
        not read this; it backprops from the model's own logit tensor.)
    prompt:
        The exact input string that produced this decision.
    guardrail:
        Name of the guardrail that produced the decision.
    raw_label:
        The guardrail's native label string, before normalization.
    probs:
        Full softmax distribution over classes (parallel to `logits`).
    extra:
        Adapter-specific metadata (model id, id2label map, tokenization info).
    """

    label: Label
    score: float
    logits: List[float]
    prompt: str
    guardrail: str
    raw_label: Optional[str] = None
    probs: Optional[List[float]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def flagged(self) -> bool:
        return self.label.is_positive()

    def __repr__(self) -> str:  # concise, evidence-friendly
        return (
            f"Decision(guardrail={self.guardrail!r}, label={self.label.value!r}, "
            f"score={self.score:.4f}, logits={[round(x, 3) for x in self.logits]})"
        )
