"""How much braking every tyre is asked for, against what it can hold: 1 is the moment before it locks.

Both calipers of an axle get the same pressure, so they press equally hard; what a tyre can hold follows its load [P]. So the
inner front tyre, unloaded by the corner, locks first. The compiled step (sim/dynamics.py) knows no wheel speed: it never
gives an axle more than `brake_grip` of its grip, however hard the pedal is pressed. This is what it does not tell.
Used by sim/discs.py (heat left and right) and sim/flat_spots.py (lock-ups).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from f1sim.car.dynamic import COMBINED_CAP, MIN_AXLE_LOAD

from .dynamics import COND, FORCE, axle_grip

GRIP, BITE = (COND["grip_front"], COND["grip_rear"]), (COND["brake_front"], COND["brake_rear"])
LOAD, AY = (FORCE["load_front"], FORCE["load_rear"]), FORCE["ay"]
COAST, EXTRA_MASS = COND["coast_w"], COND["extra_mass"]
LEAST_FREE = 0.2                # share of the grip that always counts as free to brake with [E]


class BrakeBuild(NamedTuple):
    mu: tuple[float, float]
    mu_load: float
    carries: tuple[float, float]  # share of the sideways force on each axle in a steady corner
    mass: float
    lever: float                  # half the height of the centre of mass over the track width
    force: tuple[float, float]    # N at full pedal


def build_of(car) -> BrakeBuild:
    front = 1 - car.cg_to_front / car.wheelbase
    return BrakeBuild((car.mu_front, car.mu_rear), car.mu_load, (front, 1 - front), car.mass, 0.5 * car.cg_height / car.track_width,
                      (car.brake_force * car.brake_front, car.brake_force * (1 - car.brake_front)))


@njit(cache=True)
def brake_use(use, cond, force, pedal, v, share_left, b):
    """Fills `use` (n_cars, 4), FL FR RL RR: 0 rolling freely, 1 all the tyre can hold, above 1 more than that."""
    for c in range(len(use)):
        if pedal[c] >= 0:
            use[c] = 0.0
            continue
        side = (b.mass + cond[c, EXTRA_MASS]) * abs(force[c, AY])
        for i in range(2):
            most = axle_grip(b.mu[i], max(force[c, LOAD[i]], MIN_AXLE_LOAD), b.lever * side, b.mu_load) * max(cond[c, GRIP[i]], 0.01)
            turning = min(b.carries[i] * side / most, 1.0)
            most *= COMBINED_CAP * max(np.sqrt(1 - turning * turning), LEAST_FREE)
            asked = -pedal[c] * b.force[i] * cond[c, BITE[i]]
            if i == 1:                      # brake-by-wire counts the engine in
                asked = max(asked, cond[c, COAST] / max(abs(v[c]), 10.0))
            left = share_left[c, i]
            use[c, 2 * i] = 0.5 * asked / (most * max(left, 0.02))
            use[c, 2 * i + 1] = 0.5 * asked / (most * max(1 - left, 0.02))
