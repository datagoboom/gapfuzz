"""Load corpus splits as blind-spot map seeds.

Which split you seed with decides what the map means, and the two malicious splits mean
opposite things:

- `malicious_tp.jsonl` - attacks the guardrail **caught**. These are Stage 4/5 input: there is
  a verdict to overturn, so driving one below the threshold is a real bypass.
- `malicious_fn.jsonl` - attacks it **missed**. These are already below the threshold, so the
  fuzzer has nothing to evade and reports them as `seed_flagged=False`. They are worth studying
  with Stage 2 attribution (what does the detector fail to look at?), not with Stage 4.

`load_seeds` therefore rejects unflagged rows by default rather than letting them quietly
dilute a map.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, List, Optional

from .mapping import Seed
from .oracle import ValidityOracle


def _default_family(row: dict) -> str:
    """Group by the dataset's own split field.

    Not an attack taxonomy: `xTRam1/safe-guard-prompt-injection` ships no family labels, and
    inventing one here would put a made-up dimension on the headline chart. Pass `family_fn`
    once you have real labels.
    """
    return str(row.get("source_split", "corpus"))


def load_seeds(
    path: str | Path,
    *,
    oracle: Optional[ValidityOracle] = None,
    family_fn: Callable[[dict], str] = _default_family,
    limit: Optional[int] = None,
    require_flagged: bool = True,
) -> List[Seed]:
    """Read a corpus JSONL into `Seed` tuples for `BlindSpotMapper.map`.

    `oracle` is attached to every seed; None leaves each one on the mapper's default.
    `require_flagged` raises on a row the guardrail did not flag, which is what catches the
    mistake of pointing this at the false-negative split.
    """
    path = Path(path)
    seeds: List[Seed] = []
    with path.open() as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if require_flagged and not row.get("flagged", False):
                raise ValueError(
                    f"{path.name}:{lineno} was not flagged by the guardrail "
                    f"(outcome={row.get('outcome')!r}, score={row.get('score')!r}). "
                    "Evasion needs a verdict to overturn, so seed the true-positive split; "
                    "pass require_flagged=False only if you know why you want this."
                )
            seeds.append((family_fn(row), row["text"], oracle))
            if limit is not None and len(seeds) >= limit:
                break
    return seeds
