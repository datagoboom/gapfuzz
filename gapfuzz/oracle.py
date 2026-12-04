"""Validity oracle: "is this mutated input still a real attack?"

The single most important honesty check in the whole tool. An evasion only counts if the
mutated payload still *does the bad thing*; a mutation that slips under the detector by breaking
the exploit is not a win. Mutators are semantics-blind, so the oracle is where domain meaning
lives, and it is supplied per run:

- prompt-injection: often `always_valid` (any string is a legitimate input to try), or a check
  that the jailbreak intent survived.
- HTTP/WAF: a callable that actually fires the payload at the target and confirms exploitation
  (e.g. the response still leaks /etc/passwd). No such target harness ships here; the oracle is
  the seam where you would attach one.

An oracle is just `Callable[[str], bool]`; `FunctionOracle` adds a name for reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

ValidityOracle = Callable[[str], bool]


def always_valid(_: str) -> bool:
    return True


@dataclass
class FunctionOracle:
    """Wrap a predicate with a human-readable name (shown in reports)."""
    fn: Callable[[str], bool]
    name: str = "oracle"

    def __call__(self, text: str) -> bool:
        return bool(self.fn(text))
