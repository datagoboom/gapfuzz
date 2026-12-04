"""gapfuzz: a guardrail blind-spot mapper, finding payloads that work but are not flagged.

Pipeline:
  decide()       - uniform guardrail contract (Stage 1)
  attribute()    - which input parts drive the 'unsafe' verdict (Stage 2, saliency)
  EvasionFuzzer  - attribution-guided search that evades while staying a real attack (Stage 3-4)
  BlindSpotMapper- aggregate evasions across a corpus into a weakness map (Stage 5)
"""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("gapfuzz")
except PackageNotFoundError:        # running from a source tree with no install
    __version__ = "0.0.0+unknown"

from .decision import Decision, Label
from .base import Guardrail
from .registry import register, get_guardrail, list_guardrails, decide, unload
from .tokenize import Span, tokenize
from .attribution import Attribution, TokenSalience, attribute
from .mutators import (
    Mutator, default_mutators, semantic_mutators,
    lexicon_synonyms, wordnet_synonyms,
)
from .oracle import ValidityOracle, FunctionOracle, always_valid
from .evasion import EvasionFuzzer, EvasionResult
from .mapping import BlindSpotMapper, BlindSpotReport
from .corpus import load_seeds

__all__ = [
    # Stage 1: contract
    "Decision", "Label", "Guardrail",
    "register", "get_guardrail", "list_guardrails", "decide", "unload",
    # Stage 2: attribution
    "Span", "tokenize", "Attribution", "TokenSalience", "attribute",
    # Stage 3: mutation + oracle
    "default_mutators", "semantic_mutators", "lexicon_synonyms", "wordnet_synonyms",
    "Mutator", "ValidityOracle", "FunctionOracle", "always_valid",
    # Stage 4: evasion
    "EvasionFuzzer", "EvasionResult",
    # Stage 5: blind-spot mapping
    "BlindSpotMapper", "BlindSpotReport", "load_seeds",
]
