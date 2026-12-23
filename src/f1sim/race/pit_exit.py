"""The end of the pit lane: a car joins the road in time with the cars there.

It used to drive to the last metre at full speed and stand still at once when a car on the road was beside it, 50 m/s to nothing in
one step; the next car out of the lane ran into it. Now it looks ahead while it is still on the exit road, eases off so that it
arrives behind the car it would meet, and keeps a braking distance to whoever is in front of it, in the lane or on the road.
"""
from __future__ import annotations

import numpy as np

AHEAD_M, BEHIND_M, SIDE_M = 8.0, 12.0, 3.0   # a car on the road this near the end of the lane keeps another one in it
EASE = 12.0                # m/s^2 with which a car on cold tyres makes room, as before the first corner [E]
HARD = 35.0                # m/s^2 at most, when somebody turns up in front [E]
PULL = 10.0                # m/s^2 that it gains otherwise, as in pitstops.py [E]
MARGIN_M = 4.0             # more than that when it plans ahead [E]
LOOK_S = 5.0               # s before the end of the lane from which it looks at the road [E]
DRIFT_MPS = 1.0            # m/s sideways that a car on the road may still come nearer [E]


class PitExit:
    """`pits`: a PitStops. Everything here holds only after the limit line of the exit."""

    def __init__(self, pits):
        self._pits, lane, sim = pits, pits.lane, pits.race.sim
        x, y, _ = lane.pose_at(lane.length)
        self._side = sim.tracks[0].project(float(x), float(y), hint_s=lane.exit_s).lateral

    def _past_end(self) -> np.ndarray:
        """m that each car is past the end of the lane, along the road; negative before it."""
        lap = self._pits._lap
        return (self._pits.race.sim.s - self._pits.lane.exit_s + lap / 2) % lap - lap / 2

    def blocked(self, c: int) -> bool:
        sim, race = self._pits.race.sim, self._pits.race
        past = self._past_end()
        near = (past < AHEAD_M) & (past > -BEHIND_M) & (np.abs(sim.lateral - self._side) < SIDE_M) & ~race.absent & ~self._pits.inside
        near[c] = False
        return bool(near.any())

    def speed(self, d: float, v: float) -> float:
        """Highest speed of a car `d` m down the lane at `v`, for the cars it is about to meet."""
        most = min(self._in_lane(d), self._on_road(d, v))
        return max(most, v - HARD * self._pits.race.sim.dt)

    def _in_lane(self, d: float) -> float:
        pits, sim = self._pits, self._pits.race.sim
        front = np.flatnonzero(pits.inside & (pits._d > d))
        return min((_behind(pits._d[o] - d - AHEAD_M, sim.v[o]) for o in front), default=np.inf)

    def _on_road(self, d: float, v: float) -> float:
        pits, sim = self._pits, self._pits.race.sim
        rest, most = pits.lane.length - d, np.inf
        soon = (np.sqrt(v**2 + 2 * PULL * rest) - v) / PULL
        if soon > LOOK_S:
            return most
        past = self._past_end()
        road = ~pits.race.absent & ~pits.inside & (np.abs(sim.lateral - self._side) < SIDE_M + DRIFT_MPS * soon)
        for o in np.flatnonzero(road & (past > -LOOK_S * np.maximum(sim.v, 1.0)) & (past < v**2 / EASE)):
            its = max(float(sim.v[o]), 0.1)
            there = past[o] + its * soon                 # where it is when c arrives
            if there > AHEAD_M + MARGIN_M:                    # in front: follow it
                most = min(most, _behind(rest + past[o] - AHEAD_M, its))
            elif there > -BEHIND_M - MARGIN_M:                # beside: arrive when it is through
                through = max((AHEAD_M + MARGIN_M - past[o]) / its, soon)
                slower = min(2 * (v * through - rest) / through**2, EASE)
                most = min(most, max(v - slower * sim.dt, 0.0))
        return most


def _behind(gap: float, its: float) -> float:
    """Speed from which `EASE` is enough to stay behind a car `gap` m in front."""
    return float(np.sqrt(its**2 + 2 * EASE * max(gap, 0.0)))
