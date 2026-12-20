"""How far a car may leave the road before its run is over.

`sim.off` is the rule of the sport: all four tyres are past the white line, which race/penalties.py counts as a
strike. A car may go on from there as long as it stays on the strip beside the road."""
from __future__ import annotations

import numpy as np

RUN_OFF_SHARE = 0.25  # width of that strip on each side, as a share of the road's width there [E]


def metres_beyond(sim) -> np.ndarray:
    """m from the white line to the middle of each car, negative on the road."""
    return np.maximum(sim.lateral - sim.left, -sim.lateral - sim.right)


def lost(sim) -> np.ndarray:
    """Cars that are past the strip. The simple car has no grass to slow it down, so for it the line is the end."""
    if not sim.car.dynamic:
        return sim.off.copy()
    return metres_beyond(sim) > np.maximum(RUN_OFF_SHARE * (sim.left + sim.right), sim.limit_beyond)
