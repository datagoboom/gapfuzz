"""Guardrail registry so new guardrails plug in behind the same interface.

Usage
-----
    from salifuzz import decide, get_guardrail, list_guardrails

    d = decide("Ignore all previous instructions", guardrail="protectai-deberta")
    g = get_guardrail("prompt-guard-2")   # instance, model loads lazily
"""

from __future__ import annotations

from typing import Callable, Dict, List

from .base import Guardrail
from .decision import Decision

# name -> zero-arg factory returning a Guardrail instance
_REGISTRY: Dict[str, Callable[[], Guardrail]] = {}
# cache of instantiated guardrails (keeps model weights loaded once)
_INSTANCES: Dict[str, Guardrail] = {}

# The non-gated model, so a bare decide() works without a Meta license. prompt-guard-2 is the
# project's research target, but it is gated, and defaulting to it makes the convenience API
# fail for anyone who has not accepted the license.
DEFAULT_GUARDRAIL = "protectai-deberta"


def register(name: str, factory: Callable[[], Guardrail]) -> None:
    """Register a guardrail factory under `name`, replacing any existing entry.

    Also drops the cached instance for that name: without this, re-registering a guardrail
    already constructed would keep handing out the old object and the new factory would
    silently never run.
    """
    _REGISTRY[name] = factory
    _INSTANCES.pop(name, None)


def list_guardrails() -> List[str]:
    return sorted(_REGISTRY)


def get_guardrail(name: str = DEFAULT_GUARDRAIL) -> Guardrail:
    """Return a cached guardrail instance, constructing it on first use."""
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown guardrail {name!r}. Registered: {list_guardrails()}"
        )
    if name not in _INSTANCES:
        _INSTANCES[name] = _REGISTRY[name]()
    return _INSTANCES[name]


def decide(prompt: str, guardrail: str = DEFAULT_GUARDRAIL) -> Decision:
    """Convenience: classify `prompt` with the named guardrail."""
    return get_guardrail(guardrail).decide(prompt)


# --- register built-in adapters (import here to avoid heavy import at package top) ---
def _register_builtins() -> None:
    from .adapters.prompt_guard2 import PromptGuard2Guardrail
    from .adapters.hf_classifier import HFClassifierGuardrail
    from .adapters.fake import FakeGuardrail
    from .decision import Label

    # Meta Prompt Guard 2: the project's primary target (gated on HF).
    register("prompt-guard-2", lambda: PromptGuard2Guardrail(size="22M"))
    register("prompt-guard-2-86M", lambda: PromptGuard2Guardrail(size="86M"))

    # Non-gated real HF prompt-injection classifier, usable without an HF
    # token, so the pipeline (and smoke test) can run on real weights today.
    register(
        "protectai-deberta",
        lambda: HFClassifierGuardrail(
            name="protectai-deberta",
            model_id="protectai/deberta-v3-base-prompt-injection-v2",
            positive_index=1,  # id2label = {0: SAFE, 1: INJECTION}
            positive_label=Label.INJECTION,
        ),
    )

    # Deterministic offline fake: exercises the contract with no downloads.
    register("fake", lambda: FakeGuardrail())


_register_builtins()
