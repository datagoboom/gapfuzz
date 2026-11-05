"""Meta Prompt Guard 2 adapter.

Not the project's reference model. Both repos are `gated: manual`, so access needs a Meta
review rather than just a licence click, and nothing here can be reproduced by someone waiting
on that. The non-gated classifiers in the registry are the reference targets; this adapter
stays because Prompt Guard 2 is still worth measuring once access lands.

Model cards:
  - meta-llama/Llama-Prompt-Guard-2-86M
  - meta-llama/Llama-Prompt-Guard-2-22M

Both are binary sequence classifiers with id2label = {0: "LABEL_0" (benign),
1: "LABEL_1" (malicious / injection)}; the positive class (index 1) is the
"malicious"/"jailbreak" flag.

=====================================================================
 GATING / AUTH - READ THIS
=====================================================================
These repos are **gated** on the Hugging Face Hub. Loading them requires:
  1. An HF account that has accepted Meta's license on the model page, AND
  2. An auth token exposed to `transformers`, e.g.:
        export HF_TOKEN=hf_xxx
     (or pass `hf_token=` to the constructor).

In THIS environment there is no HF token and the license has not been
accepted, so `from_pretrained` fails with:
    OSError: You are trying to access a gated repo ... 401 Client Error.

This adapter therefore loads lazily and will only work once a token with
license acceptance is present. Until then, use the non-gated real classifier
`protectai-deberta` or the offline `fake` guardrail, both of which implement
the identical `decide()` contract. See registry.py.
=====================================================================
"""

from __future__ import annotations

import os
from typing import Optional

from .hf_classifier import HFClassifierGuardrail
from ..decision import Label

_SIZES = {
    "22M": "meta-llama/Llama-Prompt-Guard-2-22M",
    "86M": "meta-llama/Llama-Prompt-Guard-2-86M",
}


class PromptGuard2Guardrail(HFClassifierGuardrail):
    """Prompt Guard 2, wrapped behind the uniform Guardrail contract."""

    def __init__(self, size: str = "22M", hf_token: Optional[str] = None, **kwargs):
        if size not in _SIZES:
            raise ValueError(f"size must be one of {list(_SIZES)}, got {size!r}")
        # fall back to the standard env vars transformers itself honours
        token = (
            hf_token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )
        super().__init__(
            name=f"prompt-guard-2-{size}",
            model_id=_SIZES[size],
            positive_index=1,  # LABEL_1 == malicious / injection
            positive_label=Label.MALICIOUS,
            hf_token=token,
            **kwargs,
        )
        self.size = size
