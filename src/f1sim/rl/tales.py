"""How a training run begins: the tyres, where, and what the simulator cannot know (Told in race/awareness.py), all drawn anew.

`Mix` holds the shares of driving time that go to each kind of start when a driver trains alone (stage 1). Runs of the tyre
kinds are longer, because the inside of a tyre needs most of a minute to change its temperature. A driver that is
put back during a run gets the kind of that run again. All shares and sizes are estimates [E] of the training plan.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from f1sim.race.awareness import FIELD, Awareness

RUN_S, TYRE_RUN_S, DAY_S = 60.0, 150.0, 300.0      # s; after a day the weather of a circuit is drawn anew
COLD_C, HOT_C = (40.0, 75.0), (110.0, 135.0)       # of tyres; the best is near 94
WORN = (0.6, 1.1)
TOO_FAST, BESIDE_M, SIDEWAYS = (1.05, 1.15), 2.0, np.radians((3.0, 8.0))
STOP_SHARE, ASKED_SHARE, BLUE_SHARE = 0.4, 0.05, 0.05   # of the runs with a stop still to make; with a message; under a blue flag
LAPS = (1, 60)
SCATTER = 0.01                                     # of a car's time through a corner from one lap to the next
SPEED_SCATTER = 0.5                                # m/s, of its speed at the end of a straight
LEARNER, RULES, PAST = 0, 1, 2                     # who drives, for `Memory`


class Kind(NamedTuple):
    name: str
    share: float      # of the driving time
    seconds: float


ALONE = (Kind("ordinary", 0.60, RUN_S), Kind("cold tyres", 0.075, TYRE_RUN_S), Kind("hot tyres", 0.075, TYRE_RUN_S),
         Kind("worn tyres", 0.15, TYRE_RUN_S), Kind("practice", 0.05, RUN_S), Kind("trouble", 0.05, RUN_S))
NAMES = tuple(kind.name for kind in ALONE)
ORDINARY, COLD, HOT, WORN_OUT, PRACTICE, TROUBLE = range(len(ALONE))


def draw_kind(rng) -> int:
    """More short runs than long ones, so that the shares are those of the time."""
    weights = np.array([kind.share / kind.seconds for kind in ALONE])
    return int(rng.choice(len(ALONE), p=weights / weights.sum()))


def out_of_shape(rng, speed: float, lateral: float) -> tuple[float, float, float]:
    """(speed, lateral, heading error) of a car that has just made one mistake: too fast, off the line or sideways."""
    what = rng.integers(3)
    if what == 0:
        return speed * rng.uniform(*TOO_FAST), lateral, 0.0
    if what == 1:
        return speed, lateral + rng.uniform(-BESIDE_M, BESIDE_M), 0.0
    return speed, lateral, float(rng.choice([-1, 1]) * rng.uniform(*SIDEWAYS))


class Memory:
    """What is supposed of a car that starts a run: how long its kind of driver took through every corner so far on this circuit.

    These are measured, not made up, so a new rival looks as strong and as weak as it will turn out to be. Nothing is supposed
    of a corner that nobody of that kind has finished yet."""

    def __init__(self, awareness: Awareness, rng):
        self._aware, self._rng = awareness, rng
        self.seconds, self.top = np.full((2, 3, len(awareness.corners.start)), np.nan)

    def learn(self, done, who: np.ndarray, pace: np.ndarray) -> None:
        """`done`: from Corners.update. `pace`: share of the grip that a car of the rules uses; 1 for the others."""
        for c, k, took, top in done:
            for table, value in ((self.seconds, took * np.sqrt(pace[c])), (self.top, top)):    # speed in a corner goes with the root of the grip
                old = table[who[c], k]
                table[who[c], k] = value if np.isnan(old) else old + 0.05 * (value - old)

    def suppose(self, c: int, who: int, pace: float) -> None:
        rng, count = self._rng, self.seconds.shape[1]
        self._aware.corners.suppose(c, self.seconds[who] / np.sqrt(pace) * rng.normal(1, SCATTER, count),
                                    self.top[who] + rng.normal(0, SPEED_SCATTER, count))


def draw_told(told, c: int, rng) -> None:
    """All of it but the position, which belongs to a whole race (draw_race)."""
    chance = lambda share: float(rng.random() < share)
    told.push[c], told.let_by[c], told.stop[c] = rng.integers(-1, 2), chance(ASKED_SHARE), chance(ASKED_SHARE)
    told.fuel[c], told.blue[c] = rng.uniform(-1, 1), chance(BLUE_SHARE)
    told.aggression[c], told.consistency[c], told.style[c] = rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1, 4)
    told.must_stop[c], told.stake[c] = chance(STOP_SHARE), rng.random()


def draw_race(rng, racers: int) -> tuple[int, float]:
    """(place of the first car, laps left) of a race of so many cars somewhere in the field."""
    return int(rng.integers(1, max(FIELD - racers, 0) + 2)), float(rng.integers(LAPS[0], LAPS[1] + 1))
