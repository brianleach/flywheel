"""Paired comparison of two models' per-row scores on the same eval rows.

Both models answer the same rows, so the comparison bootstraps the per-row
differences rather than the two means: row difficulty cancels out, and the
interval is much tighter than comparing two independent averages.
"""

import math
import random
from dataclasses import dataclass
from statistics import NormalDist, stdev

CONFIDENCE = 0.95
RESAMPLES = 10_000
TIE = 1e-9


@dataclass
class Comparison:
    candidate: float
    champion: float
    delta: float
    low: float
    high: float
    wins: int
    ties: int
    losses: int
    margin: float
    rows_needed: int | None
    """Rows for an interval of plus or minus the margin at the observed spread."""

    def summary(self) -> str:
        needed = (
            ""
            if self.rows_needed is None
            else f"; about {self.rows_needed} rows give an interval of +/-{self.margin}"
        )
        return (
            f"delta {self.delta:+.4f}, "
            f"{CONFIDENCE:.0%} interval [{self.low:+.4f}, {self.high:+.4f}]; "
            f"{self.wins} better, {self.ties} tied, {self.losses} worse{needed}"
        )


def compare(candidate: list[float], champion: list[float], margin: float) -> Comparison:
    deltas = [c - h for c, h in zip(candidate, champion, strict=True)]
    n = len(deltas)
    rng = random.Random(0)
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(RESAMPLES))
    tail = (1 - CONFIDENCE) / 2
    spread = stdev(deltas) if n > 1 else 0.0
    z = NormalDist().inv_cdf(1 - tail)
    return Comparison(
        candidate=sum(candidate) / n,
        champion=sum(champion) / n,
        delta=sum(deltas) / n,
        low=means[int(tail * RESAMPLES)],
        high=means[math.ceil((1 - tail) * RESAMPLES) - 1],
        wins=sum(d > TIE for d in deltas),
        ties=sum(abs(d) <= TIE for d in deltas),
        losses=sum(d < -TIE for d in deltas),
        margin=margin,
        rows_needed=math.ceil((z * spread / margin) ** 2) if margin > 0 else None,
    )
