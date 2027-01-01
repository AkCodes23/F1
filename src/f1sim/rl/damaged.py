"""Cars of training races that begin a run with something broken, so that a driver learns to nurse one.

What contact breaks during a run is decided by sim/crash.py, as in a race. That alone would give too few damaged cars to learn from. A car
with more than this broken comes in at once in a race (race/trouble.py), and the rules drive it there.
"""
from __future__ import annotations

import numpy as np

from f1sim.sim.damage import BRAKES, ENGINE

SHARE = 0.10                # of the runs in races of a mix [E]
COST = 2.0                  # a whole front wing, 13 s a lap [M in crash.py], or a flat tyre: about a stop's time, as a stop mends it [E]
HARMED = 0.02               # of a wing and the like: what the stewards call harm [E]
WHAT = ("front wing", "floor", "suspension", "flat tyre", "engine", "brakes")
OFTEN = (0.35, 0.25, 0.15, 0.10, 0.10, 0.05)
NOSE, FLOOR, WHEEL = (0.10, 0.38), (0.10, 0.50), (0.15, 0.50)      # share that is broken
PUNCTURE_S = 6.0


def draw(trouble, c: int, rng) -> str:
    """Breaks one thing on car c. Returns what."""
    damage, what = trouble.damage, WHAT[rng.choice(len(WHAT), p=OFTEN)]
    side, wheel = rng.uniform(-1, 1), int(rng.integers(4))
    if what == "front wing":
        damage.nose[c] = rng.uniform(*NOSE)
        damage.nose_side[c] = side * damage.nose[c]
    elif what == "floor":
        damage.floor[c] = rng.uniform(*FLOOR)
        damage.floor_side[c] = side * damage.floor[c]
    elif what == "suspension":
        damage.suspension[c, wheel] = 1 - rng.uniform(*WHEEL)
    elif what == "flat tyre":
        trouble._pressures.puncture(c, wheel, PUNCTURE_S)
    else:
        damage.failed[c, ENGINE if what == "engine" else BRAKES] = True
    return what
