import os
from pathlib import Path

# Keep all HF downloads inside the project directory (sandbox-friendly).
_CACHE = Path(__file__).resolve().parent.parent / ".hf_cache"
os.environ.setdefault("HF_HOME", str(_CACHE))
