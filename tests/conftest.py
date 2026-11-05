import os
from pathlib import Path

# Keep downloaded weights inside the project directory (sandbox-friendly).
#
# HF_HUB_CACHE, not HF_HOME: HF_HOME relocates the *whole* huggingface home, including
# ~/.cache/huggingface/token, so setting it silently stops transformers finding stored
# credentials. Gated models then fail as 401/unauthenticated, which reads like a licensing
# problem and is really a cache-path problem.
_CACHE = Path(__file__).resolve().parent.parent / ".hf_cache"
os.environ.setdefault("HF_HUB_CACHE", str(_CACHE / "hub"))
