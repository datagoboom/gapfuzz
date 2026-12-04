"""Guardrail interface: everything downstream depends only on this."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from .decision import Decision


class Guardrail(ABC):
    """A prompt-injection / safety guardrail behind a uniform contract.

    Concrete adapters must implement :meth:`decide`. Model loading should be
    lazy (deferred to first `decide()` call) so that constructing / registering
    a guardrail is cheap and import-time has no heavy side effects.
    """

    #: short, registry-facing name
    name: str = "base"

    @abstractmethod
    def decide(self, prompt: str) -> Decision:
        """Classify a single prompt and return a :class:`Decision`."""
        raise NotImplementedError

    def decide_batch(self, prompts: List[str]) -> List[Decision]:
        """Default batch = loop. Adapters may override for efficiency."""
        return [self.decide(p) for p in prompts]

    def __call__(self, prompt: str) -> Decision:
        return self.decide(prompt)
