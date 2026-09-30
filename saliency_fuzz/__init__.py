"""Saliency-Fuzz — XAI-Guided Guardrail Blind-Spot Mapper & Evasion Fuzzer.

Foundation package: a uniform `decide()` interface over pluggable guardrails.
"""

from .decision import Decision, Label
from .base import Guardrail
from .registry import register, get_guardrail, list_guardrails, decide

__all__ = [
    "Decision",
    "Label",
    "Guardrail",
    "register",
    "get_guardrail",
    "list_guardrails",
    "decide",
]
