"""The crew at the box: what is done when during a stop, what goes wrong, and how much crews differ.

The time of the whole stop comes from slow_stops.py, so the field as a whole stands as long as the real one. This file
divides it: both jacks, four wheels side by side, the drop, the green light. The slowest wheel decides.

[R] formula1.com, "Anatomy of a pit stop" and "Gone in 1.9 seconds": in a stop of 2.2 s the front jack is up at 0.3 s and the
new wheel is on at 1.2 s; three people work at each wheel. [M] 509 stops of 2025 (OpenF1): 17% of the spread of the standing time
lies between teams (chance alone stays below 2%), medians from 2.3 to 3.0 s. [E] everything else: no times for a single wheel are
published. Which invented team has which crew is made up.
"""
from __future__ import annotations

from statistics import NormalDist
from typing import NamedTuple

import numpy as np

WHEELS = ("front left", "front right", "rear left", "rear right")
TYPICAL_S = 2.2
JACKS, NUT_OFF, OLD_OFF, NEW_ON, TIGHT, DROP, GREEN = 0.30, 0.45, 0.80, 1.20, 1.65, 1.80, 2.00  # s, of a stop of TYPICAL_S
LONGEST_CLEAN_S = 2.9     # a longer stop has a reason [E]
SPREAD = 0.12             # the quickest wheel is done up to this share sooner than the slowest [E]
FAULTS = {"": 0.0, "stuck nut": 0.30, "wheel does not go on": 0.20, "nut does not tighten": 0.20, "jack slips": 0.10,
          "stops off the marks": 0.10, "slow getaway": 0.10}  # share of the slow stops [E]
EVERYTHING = ("jack slips", "stops off the marks")          # these hold up all four wheels
CREWS = 11
BETWEEN_CREWS = 0.17      # share of the variance [M]

_NORMAL = NormalDist()
_SCORES = np.array([_NORMAL.inv_cdf((k + 0.5) / CREWS) for k in range(CREWS)])
_SKILL = (_SCORES / _SCORES.std())[[3, 7, 0, 9, 5, 1, 8, 4, 10, 2, 6]]  # below zero: quick


class Wheel(NamedTuple):
    """Seconds after the car stood still."""
    nut_off: float
    old_off: float
    new_on: float
    tight: float


class Work(NamedTuple):
    jacks_up: float
    wheels: tuple[Wheel, ...]   # in the order of WHEELS
    drop: float                 # both jacks down
    green: float                # the light
    total: float                # the car moves
    fault: str = ""             # a key of FAULTS
    corner: int = -1            # the wheel that went wrong
    nose: bool = False          # a new front wing too

    @property
    def slowest(self) -> int:
        return int(np.argmax([wheel.tight for wheel in self.wheels]))


def crew_luck(team: int, luck: float) -> float:
    """`luck` between 0 and 1 for the crew of a team. Over all teams the results are spread as evenly as before."""
    score = np.sqrt(1 - BETWEEN_CREWS) * _NORMAL.inv_cdf(min(max(luck, 1e-6), 1 - 1e-6))
    return _NORMAL.cdf(score + np.sqrt(BETWEEN_CREWS) * _SKILL[team % CREWS])


def plan_work(rng: np.random.Generator, total: float, nose_s: float = 0.0) -> Work:
    """Divide a stop of `total` seconds. `nose_s`: what a new front wing adds; the car stays up for it."""
    clean = min(total, LONGEST_CLEAN_S)
    pace, lost = clean / TYPICAL_S, total - clean
    fault = str(rng.choice(list(FAULTS), p=list(FAULTS.values()))) if lost > 0 else ""
    last, quicker = int(rng.integers(4)), 1 - SPREAD * rng.random(4)
    quicker[last] = 1.0
    waits = {"stuck nut": (1, 1, 1, 1), "wheel does not go on": (0, 0, 1, 1), "nut does not tighten": (0, 0, 0, 1)}.get(fault)
    everywhere = lost if fault in EVERYTHING else 0.0
    wheels = []
    for corner in range(4):
        times = JACKS + (np.array([NUT_OFF, OLD_OFF, NEW_ON, TIGHT]) - JACKS) * quicker[corner]
        late = lost * np.array(waits) if waits and corner == last else 0.0
        wheels.append(Wheel(*(float(t) for t in times * pace + everywhere + late)))
    held_up = (0.0 if fault == "slow getaway" else lost) + nose_s
    return Work(JACKS * pace + everywhere, tuple(wheels), DROP * pace + held_up, GREEN * pace + held_up, total + nose_s, fault,
                last if waits else -1, nose_s > 0)
