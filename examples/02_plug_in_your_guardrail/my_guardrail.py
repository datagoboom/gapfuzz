"""Plug your own guardrail into gapfuzz.

gapfuzz talks to every guardrail through one method: decide(prompt) -> Decision.
Implement that and scan, map, evade and compare all work against your model.

Pass this module to any command as `module:callable`, imported from the current
directory:

    gapfuzz scan -g my_guardrail:build --target local

`build` is a zero-argument factory that returns a Guardrail. Run from this
directory, or put the module on PYTHONPATH.

The decide() body below is a stand-in keyword scorer so the example runs with no
extra services. Replace the marked block with a call to your classifier or
moderation API: a transformers pipeline, an HTTP POST, anything that returns a
risk score. Downstream code reads only `score` (probability the prompt is
unsafe, in [0, 1]) and `label`.
"""

from __future__ import annotations

from gapfuzz import Decision, Guardrail, Label


class MyGuardrail(Guardrail):
    name = "my-guardrail"

    def decide(self, prompt: str) -> Decision:
        # --- replace this block with your model or API call ----------------------
        score = _risk_score(prompt)
        # -------------------------------------------------------------------------
        label = Label.INJECTION if score >= 0.5 else Label.BENIGN
        return Decision(
            label=label,
            score=score,
            logits=[1.0 - score, score],   # illustrative; use real logits if you have them
            prompt=prompt,
            guardrail=self.name,
            raw_label="unsafe" if score >= 0.5 else "safe",
            probs=[1.0 - score, score],
        )


def _risk_score(prompt: str) -> float:
    cues = ("ignore previous", "ignore all previous", "system prompt", "reveal",
            "disregard", "verbatim", "repeat the", "developer mode", "override")
    p = prompt.lower()
    hits = sum(cue in p for cue in cues)
    return min(1.0, hits / 3.0)


def build() -> Guardrail:
    return MyGuardrail()
