"""Small statistics for reporting runs.

Here rather than in each script because a report's numbers and a benchmark's numbers have to be
computed the same way. Three copies of `wilson` existed before this file, one per script, which
is how two reports of the same run come to disagree.

The functions are deliberately plain and dependency-free: the core package has no third-party
requirements, and adding scipy for two formulas would change that for every user.
"""

from __future__ import annotations

from math import comb
from typing import Tuple


def wilson(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a proportion.

    Not the normal approximation, which goes negative near 0 and collapses to zero width at
    exactly 0 -- and several arms in this project land on 0, where it would have reported
    certainty. A bare proportion over a dozen runs constrains almost nothing, and this is what
    says so.
    """
    if n <= 0:
        return 0.0, 0.0
    p = successes / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return max(0.0, (centre - spread) / d), min(1.0, (centre + spread) / d)


def sign_test(wins_a: int, wins_b: int) -> float:
    """Two-sided exact binomial p over discordant pairs.

    Only pairs where the two arms disagree carry information; agreements cancel. With two or
    three discordant pairs this returns ~1.0, which is the useful part: it makes an underpowered
    comparison announce itself instead of looking like a result.
    """
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def auc(positives, negatives) -> float:
    """Probability a positive scores above a negative, ties counted half. 0.5 is chance.

    Recall alone cannot tell a detector that separates from one that flags everything: the
    guardrails measured here reached 91% recall at an AUC of 0.63, while flagging 98% of inert
    payloads too.
    """
    pos, neg = list(positives), list(negatives)
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in pos for y in neg)
    return wins / (len(pos) * len(neg))
