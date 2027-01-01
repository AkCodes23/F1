"""Things that a training race can also have: rain and gusts, slow zones under flags. All off unless asked for.

What the driver sees of them and the two further switches are in race/cockpit.py. Every algorithm gets the same.
"""
from __future__ import annotations

import numpy as np

from f1sim.sim.batch import cached_profile

from f1sim.race.cockpit import AHEAD_M
from f1sim.race.reaction import REACTION_S

RAIN_CHANCE = 0.05                      # share of the days with a wet road; training for rain waits
WATER_MM, RAIN_MM_H = (0.1, 2.0), (0.0, 8.0)
# m/s at the car. The means of 24 real races are up to 1.8 and strong moments 3.8 (track/climate.py) [M]; from 6 on the rule driver goes off.
WIND, GUSTS = (0.0, 4.0), (0.0, 1.2)
# C of the road and how much cooler the air is. The races of the calendar have 32 to 51 C (track/climate.py) [M].
ROAD_C, AIR_BELOW_C, AIR_C = (25.0, 55.0), (8.0, 22.0), (15.0, 36.0)
INTERMEDIATE_MM, WET_MM = 0.08, 1.3     # water from which these tyres are fitted [E]
FLAG_CHANCE = 0.002                     # per step and race: about one in 25 s
FLAG_S = (8.0, 25.0)
ZONE_M = (200.0, 600.0)
WHOLE_LAP = 0.3                         # share of them that hold for the whole lap, as a virtual safety car does
ZONE_SHARE, LAP_SHARE = (0.6, 0.9), 0.7     # of the speed of the ideal lap, as in race/control.py
WRECK_M, WRECK_SHARE = (300.0, 50.0), 0.6    # before and behind a stopped car; a double yellow as in race/control_params.py
LOOKS_M = (5.0, 15.0, 30.0, 50.0, 75.0, AHEAD_M)     # where the rule driver looks for limits
SPARE = 1.03                            # times the limit that costs nothing
TOO_FAST_COST = 0.6                     # per step, times the share of speed above that: more than it brings in


class Days:
    """The weather of one circuit, drawn anew from time to time."""

    def __init__(self, sky, rng):
        self._sky, self._rng, self._usual = sky, rng, sky.weather
        self.always_dry = False      # while the rule driver teaches: on a wet road it goes off itself

    def dry(self) -> None:
        self._sky.change(rain=0.0, wind=self._usual.wind, gusts=self._usual.gusts, air_temp=self._usual.air_temp, road_temp=self._usual.road_temp)

    def new(self, rubber: float, marbles: float) -> None:
        rng, wet = self._rng, self._rng.random() < RAIN_CHANCE and not self.always_dry
        self._sky.change(rain=float(rng.uniform(*RAIN_MM_H)) if wet else 0.0, wind=float(rng.uniform(*WIND)),
                         gusts=float(rng.uniform(*GUSTS)), wind_towards=float(rng.uniform(0, 2 * np.pi)),
                         **self._warmth())
        self._sky.resurface(rubber, 0.0 if wet else marbles, float(rng.uniform(*WATER_MM)) if wet else 0.0)

    def _warmth(self) -> dict:
        road = float(self._rng.uniform(*ROAD_C))
        return {"road_temp": road, "air_temp": float(np.clip(road - self._rng.uniform(*AIR_BELOW_C), *AIR_C))}

    def tyre(self, dry: tuple[str, ...]) -> str:
        water = float(self._sky.water[0].mean())
        return "wet" if water > WET_MM else "intermediate" if water > INTERMEDIATE_MM else str(self._rng.choice(dry))


class Flags:
    """At most one slow zone at a time in every race."""

    def __init__(self, sim, race: np.ndarray, rng):
        self._sim, self._race, self._rng = sim, race, rng
        self._ideal, self._length = cached_profile(sim.names[0], sim.car), sim.tracks[0].length
        n = race.max() + 1
        self._from, self._long, self._share, self._left = np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n)
        self._lit = np.zeros(n)      # s for which it has been out: for the first REACTION_S nobody knows of it, and it costs nothing
        self._wreck, self._due, self._stays = np.full(n, np.nan), np.zeros(n), np.zeros(n)      # where a car stands, until its flag comes, and for how long
        self.clear()

    def clear(self) -> None:
        self._left[:], self._lit[:], self._wreck[:] = 0.0, 0.0, np.nan
        n = self._sim.n_cars
        self.limit, self.ahead, self.no_passing = np.full(n, np.inf), np.full(n, np.inf), np.zeros(n, dtype=bool)

    def lift(self, r: int) -> None:
        self._left[r], self._lit[r], self._wreck[r] = 0.0, 0.0, np.nan

    def warn(self, r: int, s: float, after: float, seconds: float) -> None:
        """Double yellow for a car that stands at s, from `after` seconds on."""
        self._wreck[r], self._due[r], self._stays[r] = s, after, seconds

    def show(self, r: int, s: float) -> None:
        """A slow zone for race r that begins at s."""
        rng = self._rng
        self._left[r], self._from[r], self._long[r], self._share[r] = rng.uniform(*FLAG_S), s % self._length, rng.uniform(*ZONE_M), rng.uniform(*ZONE_SHARE)

    def update(self) -> None:
        self._left = np.maximum(self._left - self._sim.dt, 0.0)
        for r in np.flatnonzero(np.isfinite(self._wreck)):
            if self._due[r] > 0:
                self._due[r] -= self._sim.dt
                continue
            self._left[r], self._share[r] = self._stays[r], WRECK_SHARE
            self._from[r], self._long[r], self._wreck[r] = (self._wreck[r] - WRECK_M[0]) % self._length, sum(WRECK_M), np.nan
        for r in np.flatnonzero((self._left == 0) & (self._rng.random(len(self._left)) < FLAG_CHANCE)):
            rng, whole = self._rng, self._rng.random() < WHOLE_LAP
            self._left[r], self._from[r] = rng.uniform(*FLAG_S), rng.uniform(0, self._length)
            self._long[r] = self._length if whole else rng.uniform(*ZONE_M)
            self._share[r] = LAP_SHARE if whole else rng.uniform(*ZONE_SHARE)
        self._lit = np.where(self._left > 0, self._lit + self._sim.dt, 0.0)
        self.limit, self.ahead = self._limit_at(0.0), self._limit_at(AHEAD_M)
        self.no_passing = np.isfinite(self.limit)

    def _limit_at(self, metres: float) -> np.ndarray:
        s, r = (self._sim.s + metres) % self._length, self._race
        inside = (self._lit[r] > REACTION_S) & (self._left[r] > 0) & ((s - self._from[r]) % self._length < self._long[r])
        ideal = self._ideal[(s / self._length * len(self._ideal)).astype(int) % len(self._ideal)]
        return np.where(inside, self._share[r] * ideal, np.inf)

    def brakes_for(self, share: float) -> np.ndarray:
        """m/s^2 at most with which every car still meets this share of each limit in view, inf where there is none."""
        most = np.full(self._sim.n_cars, np.inf)
        if (self._left > 0).any():
            for metres in LOOKS_M:
                most = np.minimum(most, ((share * self._limit_at(metres)) ** 2 - self._sim.v ** 2) / (2 * metres))
        return most

    def cost(self) -> np.ndarray:
        return TOO_FAST_COST * np.maximum(self._sim.v / np.maximum(self.limit, 5.0) - SPARE, 0.0)
