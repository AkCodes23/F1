"""Which of its three paths a race driver takes: behind, beside and in front of others, round wrecks and to the pits.

Part of RaceDrivers (drivers.py), which holds the state that these rules read and changes it once a step.
"""
from __future__ import annotations

from bisect import bisect_left

import numpy as np

from .braking import sharpest
from .overtaking import BEFORE_BRAKING_S, HELPED_MPS, LEAVE_ROOM_S, TOW_LASTS_S, attack, slingshot, threatened
from .paths import LEFT, LINE, RIGHT

OVERLAP_M, NEARLY_M = 6.0, 11.0        # along the road: beside, and beside if it is also on other ground
IN_WAY_M = 2.3             # closer sideways than this, a car ahead blocks the way
TAIL_M = 1.6               # sideways up to which a car is right behind the one ahead [E]
MOVE_S = 0.7               # s that a car needs to be out of the one ahead's way [E]
GO_ROUND_MPS = 35.0        # below this a driver steers round a car that is breaking down also while he brakes [E]
SETTLED_S = 1.0            # s before a braking point by which a move has to have begun [E]
MEET_BEFORE_S = 1.5        # ...from this long before a braking point: elsewhere there is time to sort it out [E]
MEET_S = np.linspace(0.2, 1.4, 5)      # s ahead at which a driver checks that its path stays clear of another car's [E]
STRAIGHT, STRAIGHT_S = 0.004, 1.0      # 1/m: a pass starts only if the road bends less for this long
RUN_S, RUN_FROM_S = 2.5, 0.9            # s of straight left, and s to the car ahead, from which a driver runs at it with all he has [E]
FLAP_GAIN, BOOST_GAIN = 1.0, 1.0       # m/s^2 that an open flap and the battery of an attack give over the car ahead [E]
DIVE_M = 16.0              # m to the car ahead up to which an attack goes on under braking [E]
PIT_SIDE_M = 400.0         # m before the pit entry from which a car that was called in keeps to the side of the lane [E]


class PathChoice:
    def _choose(self, c: int, others: np.ndarray, ahead: np.ndarray) -> int:
        """The path to take now. It only changes while the tyres have grip to spare, as before a braking zone."""
        wanted = self._wanted(c, others, ahead)
        slow = self.race.sim.v[c] < GO_ROUND_MPS and any(self._parking[o] and ahead[o] > 0 for o in others)   # braking behind one that breaks down
        if not (self._calm[c] or slow) or self._closing is not None and self._closing.stays(c, others, ahead, wanted):
            return self.expert.path[c]
        return wanted

    def _for_pits(self, c: int) -> bool:
        """Called in and near the entry: on the far side of the road the lane would sweep it across the track."""
        return self.race.pits is not None and self.race.pits.speed_cap(c)[0] < PIT_SIDE_M

    def _wanted(self, c: int, others: np.ndarray, ahead: np.ndarray) -> int:
        sim, path = self.race.sim, self.expert.path
        now = path[c]
        dive = self._diving(c, ahead)
        beside = [o for o in others if not self._stranded[o] and (abs(ahead[o]) < OVERLAP_M
                  or abs(ahead[o]) < NEARLY_M and abs(sim.lateral[o] - sim.lateral[c]) > IN_WAY_M and not self._in_line(c, o))
                  and not self._nose_to_tail(c, o)]
        if beside:
            self._attacks[c] |= dive
            left = sum(sim.lateral[o] > sim.lateral[c] for o in beside)
            return RIGHT if left == len(beside) else LEFT if left == 0 else now
        if self._parking[c]:
            return LEFT if sim.lateral[c] > 0.5 * (sim.left[c] - sim.right[c]) else RIGHT
        if self._for_pits(c):
            return LEFT if self.race.pits.lane.side > 0 else RIGHT
        # One that has broken down is passed as soon as it is seen to, not followed until it stands.
        wrecks = [o for o in others if (self._stranded[o] or self._parking[o]) and ahead[o] > -OVERLAP_M]
        if wrecks:  # one after the other: there may be no path that is clear of all
            nearest = min(ahead[o] for o in wrecks)
            return self._round(now, [o for o in wrecks if ahead[o] < nearest + OVERLAP_M])
        if self._closing is not None and self.race.pits is not None and self._closing.creeps(c):  # off the line, all the way to the pits
            return LEFT if self.race.pits.lane.side > 0 else RIGHT
        if dive:
            self._attacks[c] = True
            return now
        st = self._style
        front = [o for o in others if 0 < ahead[o] < max(25.0, st.pass_within_s * sim.v[c])
                 and abs(sim.lateral[o] - self.paths.lateral(LINE, sim.s[o])) < IN_WAY_M]
        if not front:
            return self._guard(c, others, ahead)
        leader = min(front, key=lambda o: ahead[o])
        faster = (sim.v[c] - sim.v[leader] > st.closing or self.pace[c] - self.pace[leader] > st.faster
                  or sim.v[leader] < 0.5 * sim.v[c])
        to_braking, turn = self._corners.ahead_of(sim.s[c])
        # On a long straight the slipstream, the flap and the battery make the speed: it is not there yet when the straight begins.
        run = self._battery is not None and to_braking > RUN_S * sim.v[c] and ahead[leader] < RUN_FROM_S * sim.v[c] and self._straight(c)
        if not faster:
            self._chasing[c] = run
            return self._guard(c, others, ahead)
        closing = sim.v[c] - sim.v[leader]
        self._chasing[c] = ahead[leader] < st.boost_s * sim.v[c] and to_braking > BEFORE_BRAKING_S[0] * sim.v[c]
        gains = closing > 0
        helped = sim.drs[c] or self.boost.on[c]
        later = max(self.pace[c] - self.pace[leader], 0.0) * self._corners.braking_m(sim.s[c])  # more grip brakes later
        if self._battery is not None:
            more = FLAP_GAIN * (float(sim.drs[c]) - float(sim.drs[leader])) + BOOST_GAIN * (float(self.boost.on[c]) - float(self.boost.on[leader]))
            reach = self._dives.commits_s * sim.v[c] + later
            go = (slingshot(ahead[leader], sim.v[c], closing, more, to_braking, sim.car.length, reach) if now == LINE else
                  attack(ahead[leader], sim.v[c], max(closing + 0.5 * more * to_braking / max(sim.v[c], 1.0), 0.0), to_braking, sim.car.length,
                         True, later, np.inf, style=self._dives))
        else:
            if helped:  # held back by the car ahead it does not show yet
                closing = max(closing, HELPED_MPS)
            go = attack(ahead[leader], sim.v[c], closing, to_braking, sim.car.length, now != LINE, later,
                        np.inf if helped else TOW_LASTS_S, style=self._dives)
        if now == LINE and to_braking < SETTLED_S * sim.v[c]:  # too late to be settled on another path when braking
            return LINE
        side = self._side(c, leader, to_braking, turn) if go and now == LINE else now
        if not go or side == LINE or now == LINE and not (gains and self._straight(c)):
            return LINE
        self._attacks[c] = True
        if self._battery is not None:
            self._dive[c] = leader
        return now if now != LINE else side

    def _diving(self, c: int, ahead: np.ndarray) -> bool:
        """Whether an attack goes on into the corner: from the last moment before the brakes until the corner is behind the car. Given up
        at the braking point, with the usual care on the brakes, no attack ever arrived beside the other."""
        o = self._dive[c]
        if o < 0:
            return False
        sim = self.race.sim
        to_braking = self._corners.ahead_of(sim.s[c])[0]
        if 0 < to_braking >= SETTLED_S * sim.v[c]:
            if self._braked[c]:
                self._dive[c], self._braked[c] = -1, False
            return False
        self._braked[c] |= to_braking == 0
        if ahead[o] > DIVE_M or ahead[o] < -DIVE_M or self.expert.path[c] == LINE or self.race.absent[o]:
            self._dive[c], self._braked[c] = -1, False
            return False
        return True

    def _side(self, c: int, leader: int, to_braking: float, turn: float) -> int:
        """Where to pass: on the inside of the next corner, else outside, and only where the leader's path leaves room all
        the way to the braking point. LINE: wait, in the slipstream."""
        sim = self.race.sim
        places = sim.s[leader] + np.linspace(MOVE_S * sim.v[c], max(to_braking, MOVE_S * sim.v[c]), 6)
        its = self.paths.lateral(self.expert.path[leader], places)
        inside, outside = (LEFT, RIGHT) if turn > 0 else (RIGHT, LEFT)
        for path in (inside, outside):
            if (np.abs(self.paths.lateral(path, places) - its) > IN_WAY_M).all():
                return path
        return LINE

    def _guard(self, c: int, others: np.ndarray, ahead: np.ndarray) -> int:
        """The racing line, or the inside of the next corner when a faster car is about to attack: one move, then keep to it."""
        sim = self.race.sim
        to_braking, turn = self._corners.ahead_of(sim.s[c])
        if self._defends[c]:
            if to_braking < BEFORE_BRAKING_S[1] * sim.v[c] or not self._calm[c]:
                return self._defends[c]
            self._defends[c] = LINE
        st = self._style
        beside = [o for o in others if self._attacked[o] and 0 < -ahead[o] < st.alongside_s * sim.v[c]]
        if beside and 0.5 * SETTLED_S * sim.v[c] < to_braking < LEAVE_ROOM_S * sim.v[c] and self._calm[c]:
            self._defends[c] = RIGHT if self.expert.path[max(beside, key=lambda o: ahead[o])] == LEFT else LEFT
            return self._defends[c]
        chasers = [o for o in others if ahead[o] < 0
                   and threatened(-ahead[o], sim.v[c], sim.v[o] - sim.v[c], to_braking, style=st)]
        if to_braking < BEFORE_BRAKING_S[0] * sim.v[c]:  # one decision for each corner
            self._alert[c] = True
        if chasers and self._alert[c] and self._may_defend(c) and self._straight(c):
            self._alert[c] = False
            if self._luck.random() < st.defends:
                self._defends[c] = LEFT if turn > 0 else RIGHT
        return self._defends[c]

    def _may_defend(self, c: int) -> bool:
        return True

    def _meet(self, c: int, o: int) -> bool:
        """Whether the paths of two cars come together shortly, as they do where a corner starts."""
        sim, path = self.race.sim, self.expert.path
        soon = (self._corners.ahead_of(sim.s[c])[0] < MEET_BEFORE_S * sim.v[c]
                or self.expert.hands and not self._straight(c))  # full throttle on the line may be a braking zone beside it
        if self._stranded[o] or path[c] == path[o] or not soon:
            return False
        places = sim.s[o] + MEET_S * max(sim.v[c], 0.0)
        return bool((np.abs(self.paths.lateral(path[c], places) - self.paths.lateral(path[o], places)) < IN_WAY_M).any())

    def _nose_to_tail(self, c: int, o: int) -> bool:
        """One right behind the other, whatever the metres along the road say of a hairpin: no reason to take another path."""
        return self._battery is not None and abs(self._side_by[c, o]) < TAIL_M and abs(self._front[c, o]) > 0.8 * self.race.sim.car.length

    def _in_line(self, c: int, o: int) -> bool:
        """Both on the racing line, one behind the other: in a hairpin that too puts them on different ground."""
        sim = self.race.sim
        return all(abs(sim.lateral[k] - self.paths.lateral(LINE, sim.s[k])) < IN_WAY_M for k in (c, o))

    def _round(self, now: int, wrecks: list[int]) -> int:
        """The path that keeps furthest from stranded cars; the present one if it is clear of them."""
        sim = self.race.sim
        stands = {o: self.paths.lateral(self.expert.path[o], sim.s[o]) if self._parking[o] and not self._stranded[o] else sim.lateral[o]
                  for o in wrecks}      # one that still rolls goes to its side of the road
        room = {path: min(abs(stands[o] - self.paths.lateral(path, sim.s[o])) for o in wrecks) for path in (LINE, LEFT, RIGHT)}
        return now if room[now] > IN_WAY_M else max(room, key=room.get)

    def _straight(self, c: int, seconds: float = STRAIGHT_S) -> bool:
        expert = self.expert
        steps = int(seconds * max(self.race.sim.v[c], 0.0) / expert._gap[LINE]) + 1
        here = bisect_left(expert.stations[LINE], self.race.sim.s[c])
        return sharpest(expert._bend[LINE], here, steps, expert._n[LINE]) < STRAIGHT
