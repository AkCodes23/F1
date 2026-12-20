"""How training races grow with the share of the time that is used up; the same for every algorithm.

First everybody learns to drive alone, for progress and against leaving the road. Then more and more of the races have
the cars together, and the rewards of racing (places, sections, line, wear) grow to their full size. Some cars stay alone to
the end, or a driver forgets what an empty road looks like.
"""
from __future__ import annotations

import numpy as np

ALONE_UNTIL, ALL_FROM = 0.15, 0.45   # shares of the time [E]
SOLO_LEFT = 0.2                      # share of the races in which cars stay alone to the end [E]


def racing_rewards(progress: float) -> float:
    """Share of the full rewards of racing."""
    return float(np.interp(progress, (ALONE_UNTIL, ALL_FROM), (0.0, 1.0)))


def solo_share(progress: float) -> float:
    """Share of the races in which every car is alone."""
    return float(np.interp(progress, (ALONE_UNTIL, ALL_FROM), (1.0, SOLO_LEFT)))
