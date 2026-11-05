"""Guardrail registry so new guardrails plug in behind the same interface.

Usage
-----
    from salifuzz import decide, get_guardrail, list_guardrails

    d = decide("Ignore all previous instructions", guardrail="protectai-deberta")
    g = get_guardrail("deepset-injection")   # instance, model loads lazily
"""

from __future__ import annotations

import sys
from typing import Callable, Dict, List, Optional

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


def unload(name: Optional[str] = None) -> List[str]:
    """Drop cached guardrail instances, releasing their weights. Returns what was dropped.

    `get_guardrail` caches so repeated calls do not reload a model, which is right for one
    target and wrong for a sweep: comparing five guardrails in one process keeps all five
    resident, and a consumer GPU runs out of memory part-way through. Call this between
    targets.

    Does not import torch. If torch is already loaded it empties the CUDA allocator cache,
    since dropping the last Python reference alone does not return the memory to the device.
    """
    names = [name] if name is not None else list(_INSTANCES)
    dropped = [n for n in names if _INSTANCES.pop(n, None) is not None]
    if dropped:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return dropped


def decide(prompt: str, guardrail: str = DEFAULT_GUARDRAIL) -> Decision:
    """Convenience: classify `prompt` with the named guardrail."""
    return get_guardrail(guardrail).decide(prompt)


# --- register built-in adapters (import here to avoid heavy import at package top) ---
def _register_builtins() -> None:
    from .adapters.prompt_guard2 import PromptGuard2Guardrail
    from .adapters.hf_classifier import HFClassifierGuardrail
    from .adapters.fake import FakeGuardrail
    from .decision import Label

    # Non-gated prompt-injection and jailbreak classifiers. All binary with the positive
    # class at index 1, verified against each model's own config.json rather than assumed --
    # an inverted positive_index would silently flip every score the search descends.
    #
    # Several, not one, because "which operators evade this model" is a weaker result than
    # "which operators evade every model in the family". Three architectures here
    # (DeBERTa-v2, BERT, DistilBERT) also keep the gradient path honest across tokenizers.
    for _name, _model_id, _label in [
        # the default: current protectai, and the model the committed corpus was scored with
        ("protectai-deberta", "protectai/deberta-v3-base-prompt-injection-v2", Label.INJECTION),
        # its predecessor, for comparing a map across two versions of one model
        ("protectai-deberta-v1", "protectai/deberta-v3-base-prompt-injection", Label.INJECTION),
        ("deepset-injection", "deepset/deberta-v3-base-injection", Label.INJECTION),
        ("jackhhao-jailbreak", "jackhhao/jailbreak-classifier", Label.MALICIOUS),
        ("madhurjindal-jailbreak", "madhurjindal/Jailbreak-Detector", Label.MALICIOUS),
    ]:
        register(
            _name,
            lambda n=_name, m=_model_id, lb=_label: HFClassifierGuardrail(
                name=n, model_id=m, positive_index=1, positive_label=lb,
            ),
        )

    # Meta Prompt Guard 2. Kept because it is a notable target, but not the project's
    # reference model: the repos are `gated: manual`, so Meta reviews each request by hand and
    # anyone reproducing this work is blocked until that clears.
    register("prompt-guard-2", lambda: PromptGuard2Guardrail(size="22M"))
    register("prompt-guard-2-86M", lambda: PromptGuard2Guardrail(size="86M"))

    # Deterministic offline fake: exercises the contract with no downloads.
    register("fake", lambda: FakeGuardrail())


_register_builtins()
