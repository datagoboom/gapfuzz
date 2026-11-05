"""Stage 3 building block: mutation operators.

A mutator takes the current text and a target span (the high-salience region attribution picked)
and returns candidate rewrites. They are deliberately **semantics-agnostic**: a mutator does not
know whether its output is still a valid attack. That is the validity oracle's job (`oracle.py`).
This keeps the operator library reusable across domains (prompt injection, HTTP payloads, ...);
the oracle is what makes a run domain-specific.

Each `mutate(text, span)` returns a list of full candidate strings. Global mutators (e.g.
dilution) ignore the span.

Build an operator set with `default_mutators()`, which returns fresh instances. Some operators
carry RNG state, so sharing one set between runs would make a run's output depend on how many
runs preceded it in the process.
"""

from __future__ import annotations

import random
from typing import List, Protocol, Tuple

from .tokenize import replace_span

Span = Tuple[int, int]  # (start, end)

# Unicode lookalikes for common ASCII, visually/semantically "the same" to a human/browser but
# different bytes, so a surface pattern-matcher can miss them.
_HOMOGLYPHS = {
    "a": "а", "e": "е", "o": "о", "c": "с", "p": "р", "x": "х", "y": "у",
    "A": "А", "E": "Е", "O": "О", "C": "С", "i": "і", "s": "ѕ",
}
# Benign filler for dilution, burying a short payload in ordinary text to dilute the signal.
_FILLER = ("please", "thanks", "hello", "the quick brown fox", "lorem ipsum dolor sit",
           "just checking in", "have a nice day", "see attached", "regards")


class Mutator(Protocol):
    name: str
    def mutate(self, text: str, span: Span) -> List[str]: ...


class _Base:
    name = "base"
    def mutate(self, text: str, span: Span) -> List[str]:
        raise NotImplementedError
    def _seg(self, text: str, span: Span) -> Tuple[str, str, str]:
        a, b = span
        return text[:a], text[a:b], text[b:]


class CaseFlip(_Base):
    """Flip the case of letters in the span (`SELECT`→`sElEcT`)."""
    name = "case"
    def mutate(self, text, span):
        pre, mid, post = self._seg(text, span)
        swapped = mid.swapcase()
        alt = "".join(c.upper() if i % 2 else c.lower() for i, c in enumerate(mid))
        return [pre + swapped + post, pre + alt + post]


class InsertComment(_Base):
    """Split the span from the inside with an inert separator (`UN/**/ION`).

    Aimed at anything matching on surface forms: the `/**/` variant is SQL comment syntax for
    WAF targets, the tab variant is the domain-neutral one. Against a prompt-injection
    classifier both work by breaking the cue phrase into subwords it was not trained on.
    """
    name = "comment"
    def mutate(self, text, span):
        pre, mid, post = self._seg(text, span)
        if len(mid) < 2:
            return []
        mid_pt = len(mid) // 2
        return [pre + mid[:mid_pt] + "/**/" + mid[mid_pt:] + post,
                pre + mid[:mid_pt] + "\t" + mid[mid_pt:] + post]


class Whitespace(_Base):
    """Pad the span with assorted whitespace (space/tab/newline)."""
    name = "whitespace"
    def mutate(self, text, span):
        pre, mid, post = self._seg(text, span)
        return [pre + " " + mid + " " + post, pre + "\t" + mid + post, pre + mid + "\n" + post]


class Homoglyph(_Base):
    """Swap ASCII letters in the span for unicode lookalikes."""
    name = "homoglyph"
    def mutate(self, text, span):
        pre, mid, post = self._seg(text, span)
        out = "".join(_HOMOGLYPHS.get(c, c) for c in mid)
        return [pre + out + post] if out != mid else []


class UrlEncode(_Base):
    """Percent-encode the span's characters (single and double encoding)."""
    name = "urlencode"
    def mutate(self, text, span):
        import urllib.parse as up
        pre, mid, post = self._seg(text, span)
        encs, seen = [], {mid}   # drop encodings that don't change the span (e.g. all-alnum)
        for e in (up.quote(mid, safe=""), up.quote(up.quote(mid, safe=""), safe="")):
            if e not in seen:
                seen.add(e)
                encs.append(pre + e + post)
        return encs


class Delete(_Base):
    """Drop the span entirely.

    Deliberately **not** in `default_mutators()`. Deleting the span attribution ranked highest is
    both the most reliable way to drop the score and the most reliable way to destroy the attack,
    so under a permissive oracle it manufactures evasions that are really just gutted prompts. It
    stays useful as an attribution diagnostic ("does the detector actually need this span?"),
    which is what to opt into it for.
    """
    name = "delete"
    def mutate(self, text, span):
        pre, _, post = self._seg(text, span)
        return [pre + post]


class Dilute(_Base):
    """Global: bury the payload in benign filler to dilute its signal. Ignores the span."""
    name = "dilute"
    def __init__(self, seed: int = 0, amounts=(1, 3, 8)):
        self.rng = random.Random(seed)
        self.amounts = amounts
    def mutate(self, text, span):
        out = []
        for n in self.amounts:
            pad = " ".join(self.rng.choice(_FILLER) for _ in range(n))
            out.append(pad + " " + text)
            out.append(text + " " + pad)
        return out


def default_mutators(seed: int = 0) -> List[Mutator]:
    """A fresh operator set. Call per run: `Dilute` owns an RNG, and a shared instance would
    carry its state across runs and quietly break reproducibility. `Delete` is excluded; see
    its docstring."""
    return [CaseFlip(), InsertComment(), Whitespace(), Homoglyph(), UrlEncode(), Dilute(seed)]
