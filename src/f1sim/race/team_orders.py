"""Team orders: the two cars of a team do not attack or block each other; a slower one ahead is asked to let the faster one by.

Everything here is [E]: teams do not publish when they ask. Orders have been legal since 2011. Never on the first lap or in the last two.
"""
from __future__ import annotations

import numpy as np

from .control import GREEN
from .paths import LINE
from .teams import team_mates

CLOSE_S, AFTER_S = 1.2, 12.0   # the second car is this near for this long
FASTER = 0.004         # ...and its driver uses this much more of the grip
GIVE_UP_S, PAUSE_S = 90.0, 180.0   # how long an order stands, and until the next one
LAST_LAPS = 2


class TeamOrders:
    """`mate`: the other car of the team, -1 for none. `asked`: cars told to let it by."""

    holds = True        # who is behind his team-mate stays there unless the other one is asked to let him by

    def __init__(self, drivers):
        n = drivers.race.sim.n_cars
        self._drivers = drivers
        self.mate = team_mates(n)
        self.asked, self.given = np.zeros(n, dtype=bool), 0
        self._behind_for, self._until, self._pause = np.zeros(n), np.zeros(n), np.full(n, -np.inf)

    def update(self) -> None:
        drivers, race = self._drivers, self._drivers.race
        has, t = self.mate >= 0, race.t
        gap = np.where(has, race.distance - race.distance[self.mate], -1.0)   # to the mate behind
        racing = has & race.running & race.running[self.mate] & ~race.sim.held & ~race.sim.held[self.mate]
        laps = race.laps_done
        allowed = racing & (laps > 0) & (laps < race.laps - LAST_LAPS) & (drivers.control.state == GREEN)
        close = allowed & (gap > 0) & (gap < CLOSE_S * np.maximum(race.sim.v[self.mate], 10.0))
        self._behind_for = np.where(close, self._behind_for + race.sim.dt, np.maximum(self._behind_for - race.sim.dt, 0.0))
        new = (close & (self._behind_for > AFTER_S) & (drivers.pace[self.mate] - drivers.pace > FASTER) & ~self.asked
               & (t > self._pause) & drivers.rules)
        self._until = np.where(new, t + GIVE_UP_S, self._until)
        self._pause = np.where(new, t + PAUSE_S, self._pause)
        self._pause[self.mate[new]] = t + PAUSE_S   # it is not asked to give the place back at once
        self.given += int(new.sum())
        self.asked = (self.asked | new) & allowed & (gap > 0) & (t < self._until)

    def path(self, c: int, others: np.ndarray, ahead: np.ndarray, wanted: int) -> int:
        """No attack on the car of the same team, unless it has left the line for this one."""
        mate, drivers = self.mate[c], self._drivers
        if mate < 0 or not drivers._attacks[c] or not 0 < ahead[mate]:
            return wanted
        front = [o for o in others if ahead[o] > 0]
        if not front or min(front, key=lambda o: ahead[o]) != mate:
            return wanted
        drivers._attacks[c] = drivers._chasing[c] = False
        return LINE if drivers.expert.path[c] == LINE else wanted

    def threatens(self, c: int, ahead: np.ndarray) -> bool:
        """Whether the nearest car behind is the other one of the team: no reason to defend."""
        behind = np.where((ahead < 0) & self._drivers.control.present, -ahead, np.inf)
        behind[c] = np.inf
        return self.mate[c] >= 0 and int(behind.argmin()) == self.mate[c]
