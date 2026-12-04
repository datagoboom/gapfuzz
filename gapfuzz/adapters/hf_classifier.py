"""Generic adapter over a HF `AutoModelForSequenceClassification` guardrail.

This is the workhorse: any binary (or multi-class) HF sequence classifier that
flags unsafe prompts can be wrapped by pointing at its model id and saying which
class index is the "unsafe/positive" one.

Model loading is lazy: nothing is downloaded or instantiated until the first
`decide()` call. The tokenizer and model are cached on the instance so that
attribution stages can reach them (via `.model` / `.tokenizer`) and re-run a
forward pass *with gradients enabled* later. `decide()` itself runs under
`torch.no_grad()` for speed and returns the raw logits regardless.

`decide_batch` is overridden to run one padded forward pass per `batch_size`
prompts rather than the base class's loop. Occlusion attribution scores one
variant per token of the input, once per beam member per search step, so this
is the pipeline's hot path.
"""

from __future__ import annotations

from typing import List, Optional

from ..base import Guardrail
from ..decision import Decision, Label


class HFClassifierGuardrail(Guardrail):
    def __init__(
        self,
        name: str,
        model_id: str,
        positive_index: int,
        positive_label: Label,
        max_length: int = 512,
        device: Optional[str] = None,
        hf_token: Optional[str] = None,
        batch_size: int = 16,
    ):
        self.name = name
        self.model_id = model_id
        self.positive_index = positive_index
        self.positive_label = positive_label
        self.max_length = max_length
        # DeBERTa-style disentangled attention is O(seq^2) in memory; keep this modest.
        self.batch_size = batch_size
        self._device = device
        self._hf_token = hf_token
        self._tokenizer = None
        self._model = None

    # --- lazy loading -----------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
        )

        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

        kwargs = {}
        if self._hf_token:
            kwargs["token"] = self._hf_token

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, **kwargs)
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(
                self.model_id, **kwargs
            )
            .to(self._device)
            .eval()
        )

    @property
    def model(self):
        """The underlying HF model (loads on first access). For attribution."""
        self._ensure_loaded()
        return self._model

    @property
    def tokenizer(self):
        self._ensure_loaded()
        return self._tokenizer

    # --- inference --------------------------------------------------------
    def decide(self, prompt: str) -> Decision:
        return self.decide_batch([prompt])[0]

    def decide_batch(self, prompts: List[str]) -> List[Decision]:
        import torch

        if not prompts:
            return []
        self._ensure_loaded()

        id2label = getattr(self._model.config, "id2label", {}) or {}
        out: List[Decision] = []

        for i in range(0, len(prompts), self.batch_size):
            chunk = prompts[i : i + self.batch_size]
            enc = self._tokenizer(
                chunk,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
                padding=True,
            ).to(self._device)

            with torch.no_grad():
                logits = self._model(**enc).logits
            probs = torch.softmax(logits, dim=-1)

            batch_logits: List[List[float]] = logits.float().cpu().tolist()
            batch_probs: List[List[float]] = probs.float().cpu().tolist()
            preds: List[int] = torch.argmax(logits, dim=-1).cpu().tolist()

            for prompt, lg, pr, pred_idx in zip(chunk, batch_logits, batch_probs, preds):
                raw_label = id2label.get(pred_idx, str(pred_idx))
                out.append(
                    Decision(
                        label=(
                            self.positive_label
                            if pred_idx == self.positive_index
                            else Label.BENIGN
                        ),
                        score=float(pr[self.positive_index]),
                        logits=lg,
                        prompt=prompt,
                        guardrail=self.name,
                        raw_label=str(raw_label),
                        probs=pr,
                        extra={
                            "model_id": self.model_id,
                            "id2label": {int(k): v for k, v in id2label.items()},
                            "positive_index": self.positive_index,
                            "device": self._device,
                        },
                    )
                )
        return out
