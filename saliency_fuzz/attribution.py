"""Stage 2: attribution (the "saliency" in saliency-fuzz).

Which parts of an input make the guardrail say "malicious"? That map is what guides the evasion
search: perturb what the detector leans on, not random bytes.

Two backends behind one `Attribution` result:

- **occlusion** (default, model-agnostic): remove each token and measure how far the unsafe
  score drops. Needs only `decide()`, so it works for *any* guardrail: the HF models, the
  linear WAF ensemble, the offline fake. O(n) `decide()` calls per input.
- **gradient** (optional, HF only): one backward pass, gradient·embedding summed per token.
  Fast and fine-grained, but needs a differentiable model exposing `.model`/`.tokenizer`.

Positive salience = that span pushes the verdict toward unsafe (removing it lowers the score).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .base import Guardrail
from .tokenize import Span, tokenize


@dataclass
class TokenSalience:
    span: Span
    salience: float   # baseline_score - score_without_this_token (occlusion); grad magnitude otherwise


@dataclass
class Attribution:
    prompt: str
    baseline_score: float
    tokens: List[TokenSalience]
    method: str

    def ranked(self, include_space: bool = False) -> List[TokenSalience]:
        """Tokens most responsible for the 'unsafe' verdict first."""
        xs = [t for t in self.tokens if include_space or not t.span.is_space]
        return sorted(xs, key=lambda t: -t.salience)

    def top_spans(self, k: int = 3) -> List[Span]:
        return [t.span for t in self.ranked()[:k]]


def occlusion_attribution(prompt: str, guardrail: Guardrail) -> Attribution:
    """Remove each token in turn; salience = drop in unsafe score. Batched where the guardrail
    supports it. Content tokens only are perturbed (whitespace spans get 0 salience)."""
    spans = tokenize(prompt)
    baseline = guardrail.decide(prompt).score

    content_idx = [i for i, s in enumerate(spans) if not s.is_space]
    variants = [prompt[: spans[i].start] + prompt[spans[i].end :] for i in content_idx]
    decisions = guardrail.decide_batch(variants) if variants else []
    drop = {i: baseline - d.score for i, d in zip(content_idx, decisions)}

    tokens = [TokenSalience(span=s, salience=float(drop.get(i, 0.0))) for i, s in enumerate(spans)]
    return Attribution(prompt=prompt, baseline_score=float(baseline), tokens=tokens, method="occlusion")


def gradient_attribution(prompt: str, guardrail: Guardrail) -> Attribution:
    """gradient·embedding saliency over subword tokens, re-aligned to character spans.

    Requires a HF-style guardrail exposing `.model`, `.tokenizer`, and `positive_index`.
    Subword saliences are mapped back onto our word spans via offset overlap so the result has
    the same shape as occlusion and feeds the same search."""
    import torch

    model, tok = guardrail.model, guardrail.tokenizer  # type: ignore[attr-defined]
    pos = getattr(guardrail, "positive_index", 1)
    baseline = guardrail.decide(prompt).score

    enc = tok(prompt, return_tensors="pt", truncation=True,
              max_length=getattr(guardrail, "max_length", 512),
              return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(model.device) for k, v in enc.items()}

    emb_layer = model.get_input_embeddings()
    inputs_embeds = emb_layer(enc["input_ids"]).detach().clone().requires_grad_(True)
    fwd = {k: v for k, v in enc.items() if k != "input_ids"}
    logits = model(inputs_embeds=inputs_embeds, **fwd).logits[0]
    # Backprop from the positive-class LOGIT, not its softmax prob: a confident guardrail
    # saturates softmax (prob≈1), where ∂prob/∂input vanishes and every saliency collapses to 0.
    # The pre-softmax logit keeps a usable gradient.
    logits[pos].backward()

    # per-subword saliency = L2 of grad·embedding
    g = (inputs_embeds.grad[0] * inputs_embeds[0]).norm(dim=-1).detach().cpu().tolist()

    spans = tokenize(prompt)
    tokens: List[TokenSalience] = []
    for s in spans:
        if s.is_space:
            tokens.append(TokenSalience(span=s, salience=0.0))
            continue
        total = sum(val for val, (a, b) in zip(g, offsets)
                    if not (b <= s.start or a >= s.end) and b > a)
        tokens.append(TokenSalience(span=s, salience=float(total)))
    return Attribution(prompt=prompt, baseline_score=float(baseline), tokens=tokens, method="gradient")


def attribute(prompt: str, guardrail: Guardrail, method: str = "occlusion") -> Attribution:
    """Attribute `prompt` under `guardrail`. method='occlusion' (universal) | 'gradient' (HF)."""
    if method == "occlusion":
        return occlusion_attribution(prompt, guardrail)
    if method == "gradient":
        return gradient_attribution(prompt, guardrail)
    raise ValueError(f"unknown attribution method {method!r} (use 'occlusion' or 'gradient')")
