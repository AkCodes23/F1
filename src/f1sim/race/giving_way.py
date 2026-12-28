"""Letting a faster car by: a car that is about to be lapped, or one whose team asked for it.

The driver waits for a straight, moves to the half of the road that is clear of the racing line and goes a little slower there, so that
the car behind can stay on its line and does not have to brake.

[R] 2025 Austrian Grand Prix, Race Director's event notes: blue lights when the faster car is within 1.2 s; the driver must let it
    by "at the first available opportunity" (also the International Sporting Code, App. H 2.5.5 e)
[R] 5 s or 10 s for ignoring them: FIA 2025 Formula One penalty guidelines, 14 May 2025
[E] how many marshal posts that is. None of these papers gives a number; three is what people usually say.
"""
from __future__ import annotations

from bisect import bisect_left

import numpy as np

from .closing import CROSS_S
from .control import GREEN
from .overtaking import FOLLOW_M
from .paths import LEFT, LINE, RIGHT

IN_WAY_M = 2.3         # as in drivers.py
SIDE_M = 0.5           # m from the racing line before a car counts as occupying that side [E]
POSTS = 3              # sectors of race control that may pass before a driver who could have made way gets a penalty [E]
PENALTY = "5 s"        # [R]
STRAIGHT_S = 1.2       # the road has to be straight for this long to start with it [E]
SETTLED_S = 1.6        # s before the braking point after which nobody starts to make way [E]
MOVE_S = 0.7           # s to be out of the way
SAFE_S = 1.2           # the car behind must not arrive sooner than this while the one ahead moves over [E]
EASE, LIFT = -1.5, -10.0 # m/s^2 while the other goes by: up to ~1g off-throttle aero+engine lift [P]/[E]
NOSE_TO_TAIL_M, LET_BY_S = 28.0, 2.5  # m from middle to middle and two lengths more, and s in which such a car is let by [E]
EASED, HOLDS = 0.7, 1.0 # share of the planned speed below which nobody eases off for another, and 1/s: how firmly it is held [E]
FORGET_S = 2.0         # s: with the other car further back than this, the matter is closed [E]
BACK_M = 15.0          # with the other car further back than this at a corner, and not there within CROSS_S, the line is used again [E]
BACK_S = 0.6           # s: ...or than this. A car this near is about to go by, also where neither is much faster (Spielberg, turn 6) [E]


class GivingWay:
    """`wanted`: cars that should let `whom` by. `side`: the path each has taken for it, LINE for none. `done`: times it was let by."""

    def __init__(self, drivers):
        n = drivers.race.sim.n_cars
        self._drivers = drivers
        self.wanted, self.whom = np.zeros(n, dtype=bool), np.full(n, -1)
        self.side, self.posts = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
        self.done = np.zeros(n, dtype=np.int64)
        self.took: list[int] = []      # posts passed by each lapped car until it was passed
        self._sector = drivers.control.sector.copy()
        self._could, self._blue, self._asked = (np.zeros(n, dtype=bool) for _ in range(3))

    def update(self, asked: np.ndarray, mate: np.ndarray) -> None:
        """Once per step. `asked`: cars whose team wants them to let `mate` by."""
        control = self._drivers.control
        was, before = self.wanted, self.whom
        self._blue = control.blue & ~self._drivers.race.sim.held
        laps_more = self._drivers.race.distance - self._drivers.race.distance[:, None] > self._drivers.paths.length / 2
        behind = np.where((control.ahead < 0) & laps_more & control.present, -control.ahead, np.inf)
        lapping = np.where(self._blue, behind.argmin(axis=1), -1)
        here = np.arange(len(was))
        back = np.where(before >= 0, -control.ahead[here, before], -1.0)
        speed = np.maximum(self._drivers.race.sim.v[before], 10.0)
        still = was & ~self._asked & (back > 0) & (back < FORGET_S * speed) & control.present[before] & (control.state == GREEN)
        self.whom = np.where(self._blue, lapping, np.where(asked, mate, np.where(still, before, -1)))
        self.wanted, self._asked = self.whom >= 0, asked & ~self._blue
        over = np.flatnonzero(was & (~self.wanted | (self.whom != before)))
        for c in over:
            if control.ahead[c, before[c]] > 0:
                self.done[c] += 1
                self.took.append(int(self.posts[c]))
        self.posts[over] = 0
        self._could[over] = False
        self.posts += (self._blue | self._asked) & (control.sector != self._sector)
        self._sector = control.sector.copy()
        self.side[~self.wanted] = LINE
        self._punish()

    def _punish(self) -> None:
        """Only who had the chance and did not use it, such as a person at the wheel."""
        for c in np.flatnonzero(self._blue & self._could & (self.side == LINE) & (self.posts > POSTS)):
            self._drivers.control.give(int(c), PENALTY, "ignoring blue flags")
            self.posts[c] = 0

    def path(self, c: int, others: np.ndarray, ahead: np.ndarray, usual: int) -> int:
        """The path for car `c`, which would take `usual`."""
        if not self.wanted[c]:
            return usual
        drivers = self._drivers
        sim, to_braking = drivers.race.sim, drivers._corners.ahead_of(drivers.race.sim.s[c])[0]
        v, back = max(sim.v[c], 1.0), -ahead[self.whom[c]]
        if self.side[c] != LINE:
            soon = drivers._closing is not None and drivers._closing.arrives_in(c, self.whom[c], back) < CROSS_S
            if to_braking > 0 or back < max(BACK_M, BACK_S * sim.v[self.whom[c]]) or soon:
                return self.side[c]
            self.side[c] = LINE
            self._could[c] = False
            return usual
        near = [o for o in others if abs(ahead[o]) < sim.car.length + FOLLOW_M]
        closing = max(sim.v[self.whom[c]] - sim.v[c], 0.0)
        late = back - sim.car.length < SAFE_S * closing
        if usual != LINE or near or late or to_braking < SETTLED_S * v or not drivers._straight(c, STRAIGHT_S):
            return usual
        side = self._clear_side(c, v, to_braking)
        if side == LINE:
            return usual
        if drivers.rules[c] and not drivers._calm[c]:
            return usual
        self._could[c] = True
        if drivers.rules[c]:
            self.side[c] = side
        return side

    def _clear_side(self, c: int, v: float, to_braking: float) -> int:
        """The half of the road that keeps furthest from the racing line and from the path of the other car; LINE if none does."""
        drivers = self._drivers
        whom = int(self.whom[c])
        places = drivers.race.sim.s[c] + np.linspace(MOVE_S * v, max(min(to_braking, 3.0 * v), MOVE_S * v), 6)
        line = drivers.paths.lateral(LINE, places)
        room = {side: np.abs(drivers.paths.lateral(side, places) - line).min() for side in (LEFT, RIGHT)}
        room.pop(int(drivers.expert.path[whom]), None)
        offset = float(drivers.race.sim.lateral[whom] - drivers.paths.lateral(LINE, drivers.race.sim.s[whom]))
        if offset > SIDE_M:
            room.pop(LEFT, None)
        elif offset < -SIDE_M:
            room.pop(RIGHT, None)
        if not room:
            return LINE
        best = max(room, key=room.get)
        return best if room[best] > IN_WAY_M else LINE

    def ease(self, c: int) -> float:
        """Highest acceleration of a car that has made way and waits to be passed. The other may brake as well, for a corner or because
        it is on the same side: then neither goes by, and without a lowest speed both came to a stop on the road."""
        if self.side[c] == LINE:
            return np.inf
        sim = self._drivers.race.sim
        beside = abs(sim.lateral[c] - sim.lateral[self.whom[c]]) > IN_WAY_M     # the other has pulled out as well
        clear = beside or abs(sim.lateral[c] - self._drivers.paths.lateral(LINE, sim.s[c])) > IN_WAY_M
        if not clear:
            return np.inf
        back = max(-self._drivers.control.ahead[c, self.whom[c]], 0.0) + 2 * sim.car.length
        left = max(self._drivers._corners.ahead_of(sim.s[c])[0] / max(sim.v[c], 1.0) - 1.0, 1.0)
        if back < NOSE_TO_TAIL_M:     # it sits right behind: no reason to go on like that to the end of a long straight
            left = min(left, LET_BY_S)
        closing = sim.v[self.whom[c]] - sim.v[c]
        most = float(np.clip(-2 * (back - closing * left) / left**2, LIFT, EASE))
        if self._drivers._closing is None:     # `f1-2025`: trained drivers and their results belong to it, unchanged
            return most
        expert = self._drivers.expert
        here = bisect_left(expert.stations[LINE], sim.s[c]) % expert._n[LINE]
        planned = expert._speeds[int(np.ceil(expert.level[c]))][LINE, here]      # with the grip that there is
        return max(most, HOLDS * (EASED * float(planned) - float(sim.v[c])))
