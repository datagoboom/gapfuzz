"""Span tokenizer: domain-neutral splitting with byte-offsets preserved.

Attribution and evasion both need to point at *parts* of an input and reconstruct the whole
after editing one part. We split into word / whitespace / punctuation runs, each carrying its
`(start, end)` offsets, so any span can be replaced in place and the string rebuilt exactly.
Deliberately not model-specific (no subword tokenizer): the same spans work for an HF model, a
linear WAF, or the offline fake guardrail.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

_TOKEN = re.compile(r"\w+|\s+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int

    @property
    def is_space(self) -> bool:
        return self.text.isspace()


def tokenize(text: str) -> List[Span]:
    """Split `text` into contiguous word/space/punct spans covering it exactly."""
    return [Span(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(text)]


def replace_span(text: str, start: int, end: int, repl: str) -> str:
    """Return `text` with [start:end) replaced by `repl`."""
    return text[:start] + repl + text[end:]
