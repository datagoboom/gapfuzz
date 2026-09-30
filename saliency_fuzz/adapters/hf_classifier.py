"""Generic adapter over a HF `AutoModelForSequenceClassification` guardrail.

This is the workhorse: any binary (or multi-class) HF sequence classifier that
flags unsafe prompts can be wrapped by pointing at its model id and saying which
class index is the "unsafe/positive" one.

Model loading is lazy — nothing is downloaded or instantiated until the first
`decide()` call. The tokenizer and model are cached on the instance so that
attribution stages can reach them (via `.model` / `.tokenizer`) and re-run a
forward pass *with gradients enabled* later. `decide()` itself runs under
`torch.no_grad()` for speed and returns the raw logits regardless.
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
    ):
        self.name = name
        self.model_id = model_id
        self.positive_index = positive_index
        self.positive_label = positive_label
        self.max_length = max_length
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
        import torch

        self._ensure_loaded()
        enc = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self._device)

        with torch.no_grad():
            logits = self._model(**enc).logits[0]
        probs = torch.softmax(logits, dim=-1)

        logits_list: List[float] = logits.float().cpu().tolist()
        probs_list: List[float] = probs.float().cpu().tolist()

        score = float(probs_list[self.positive_index])
        pred_idx = int(torch.argmax(logits).item())

        id2label = getattr(self._model.config, "id2label", {}) or {}
        raw_label = id2label.get(pred_idx, str(pred_idx))

        label = self.positive_label if pred_idx == self.positive_index else Label.BENIGN

        return Decision(
            label=label,
            score=score,
            logits=logits_list,
            prompt=prompt,
            guardrail=self.name,
            raw_label=str(raw_label),
            probs=probs_list,
            extra={
                "model_id": self.model_id,
                "id2label": {int(k): v for k, v in id2label.items()},
                "positive_index": self.positive_index,
                "device": self._device,
            },
        )
