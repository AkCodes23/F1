"""Racing the car ahead and the car behind: how close to follow, and one move to defend.

Following by distance makes a driver brake together with the car ahead, long before its own braking point, so that the
gap in seconds doubles in every slow corner and nobody is ever near enough to pass. Here a driver follows by time: it may
be where the car ahead was, a moment after it was there.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from f1sim.sim.power_unit import PowerUnit

from .saving import metres_to_braking

STATION_M = 4.0            # m between the places where passing times are kept
FOLLOW_S = 0.18            # s after the car ahead, on top of a car's length and the gap below [E]
CHASE_S = 0.08             # s the same for a faster driver on the way to a braking point [E]
FIRST_LAP_S = 0.2          # s more on the first lap, when tyres and brakes are cold and everybody is near [E]
FOLLOW_M = 4.0             # m nose to tail at least
CATCH_UP, DROP_BACK, HOLD = 0.8, 4.0, 2.5   # 1/s: how fast too much and too little time are corrected, and speed [E]
RECENT_S = 8.0             # an older passing time is from another lap or before a pit stop

PULL_OUT_M, PULL_OUT_S = 6.0, 1.5   # leave the slipstream this much before the distance kept there, plus the metres
                           # gained in this time [E]
ALONGSIDE_S = 0.26         # s behind at the braking point from which a pass on the brakes can still work [E]
LATE_MOVE_S = 2.2          # s before the braking point from which braking later is a reason to pull out [E]
TOW_LASTS_S = 3.0          # s that speed won in a slipstream still helps after leaving it [E]
HELPED_MPS = 3.0           # m/s gained with the flap open or the battery in use, once the road is free [E]
DARE = 1.03                # times the usual share of grip that a driver uses while attacking [E]
LEAVE_ROOM_S = 1.8         # s before the braking point at which a driver makes room for a car that is getting alongside [E]
BOOST_S, BOOST_LEAST = 1.0, 0.15    # s behind from which the battery helps an attack; charge kept back [E]
DEFEND_S = 0.6             # s behind: a car this near may attack [E]
THREAT_MPS = 1.0           # m/s faster than the defender [E]
DEFENDS = 0.5              # share of the attacks that a driver sees coming and defends against [E]
BEFORE_BRAKING_S = (1.0, 3.5)   # when the one move may start: not under braking [R], and not half a straight early [E]
RUN_UP_M, RUN_BRAKES = 3.0, 5.0     # m nose to tail that a run in the slipstream may come down to, and m/s^2 with which it could still be ended [E]
OUT_S, LAST_OUT_S = 1.2, 2.4        # s that it takes to be out of the way of the car ahead, and s before the braking point for the last start [E]
CORNER_M = 120.0           # m of road after a braking point that tell which way the corner goes
GRID_M = 2.0


@dataclass(frozen=True)
class DrivingStyle:
    """Parameters governing how closely drivers follow, attack, use ERS, and defend."""
    follow_s: float = FOLLOW_S
    chase_s: float = CHASE_S
    dare: float = DARE
    defends: float = DEFENDS
    pass_within_s: float = 0.8
    closing: float = 1.0
    faster: float = 0.015
    alongside_s: float = ALONGSIDE_S
    commits_s: float = ALONGSIDE_S   # as alongside_s, for the driver who attacks: with more he goes back into line before braking
    late_move_s: float = LATE_MOVE_S
    boost_s: float = BOOST_S
    boost_least: float = BOOST_LEAST
    defend_s: float = DEFEND_S
    threat_mps: float = THREAT_MPS
    pace_spread: float = 0.015


STANDARD = DrivingStyle()
AGGRESSIVE = DrivingStyle(
    follow_s=0.14,
    chase_s=0.05,
    dare=1.045,
    defends=0.80,
    pass_within_s=1.25,
    closing=0.45,
    faster=0.008,
    alongside_s=0.34,
    commits_s=0.34,
    late_move_s=2.8,
    boost_s=1.4,
    boost_least=0.10,
    defend_s=0.9,
    threat_mps=0.5,
    pace_spread=0.008,
)


class Trail:
    """When each car was last at each place of the circuit, and how fast it was and braked there."""

    def __init__(self, n_cars: int, length: float):
        self._count = int(np.ceil(length / STATION_M))
        self._gap, self._length = length / self._count, length
        self.time = np.full((n_cars, self._count), -np.inf)
        self.speed, self.accel = np.zeros((2, n_cars, self._count))
        self._last = np.full(n_cars, -1)

    def update(self, t: float, s: np.ndarray, v: np.ndarray, accel: np.ndarray) -> None:
        here = (np.asarray(s) / self._gap).astype(int) % self._count
        passed = np.where(self._last < 0, 1, (here - self._last) % self._count)
        cars = np.arange(len(here))
        for back in range(3):  # a car passes at most two places in a step
            new = cars[(passed > back) & (passed < self._count // 2)]
            at = (here[new] - back) % self._count
            self.time[new, at] = t - back * self._gap / np.maximum(v[new], 1.0)
            self.speed[new, at], self.accel[new, at] = v[new], accel[new]
        self._last = np.where(passed < self._count // 2, here, self._last)

    def at(self, car: int, s: float) -> tuple[float, float, float]:
        """(time, speed, acceleration) of `car` when it was last at `s`."""
        k = int(s % self._length / self._gap) % self._count
        return self.time[car, k], self.speed[car, k], self.accel[car, k]


def follow(trail: Trail, t: float, leader: int, s: float, v: float, car_length: float,
           seconds: float = FOLLOW_S, metres: float = FOLLOW_M) -> float | None:
    """Highest acceleration of a car at `s` that keeps it `seconds` and `metres` behind; None when the leader was not here lately."""
    then, its, push = trail.at(leader, s + car_length + metres)
    behind = t - then
    if not 0 <= behind < RECENT_S:
        return None
    late = min(behind - seconds, 2.0)
    wanted = max(its, 1.0) * (1 + (CATCH_UP if late > 0 else DROP_BACK) * late)
    return push + HOLD * (wanted - v)


class Corners:
    """For every place: metres to the next braking point, and which way the corner after it goes (+1 left)."""

    def __init__(self, plan, bend: np.ndarray, length: float):
        n = len(plan.accel)
        gap = plan.line.length / n
        to_braking = metres_to_braking(plan.accel, gap)
        after = np.arange(int(CORNER_M / gap))
        turn = np.zeros(n)
        for i in range(n if np.isfinite(to_braking).all() else 0):
            bends = bend[(i + int(to_braking[i] / gap) + after) % n]
            turn[i] = np.sign(bends[np.abs(bends).argmax()])
        near = np.searchsorted(plan.line.station_s, np.arange(0.0, length, GRID_M)) % n
        self._to_braking, self._turn = to_braking[near], turn[near]
        self._braking = _braking_metres(to_braking, gap)[near]
        begins = (to_braking == 0) & (np.roll(to_braking, 1) > 0)
        self.starts = plan.line.station_s[begins]  # m of the braking points

    def braking_m(self, s: float) -> float:
        """Length of the next braking zone."""
        return self._braking[int(s / GRID_M) % len(self._braking)]

    def ahead_of(self, s: float) -> tuple[float, float]:
        k = int(s / GRID_M) % len(self._turn)
        return self._to_braking[k], self._turn[k]


def _braking_metres(to_braking: np.ndarray, gap: float) -> np.ndarray:
    """For every place, the length of the braking zone that comes next; inside one, what is left of it."""
    n, left = len(to_braking), np.zeros(len(to_braking))
    if not np.isfinite(to_braking).all():
        return left
    for i in range(2 * n - 1, -1, -1):  # twice round, because a zone may lie across the line
        left[i % n] = gap + (left[(i + 1) % n] if to_braking[(i + 1) % n] == 0 else 0.0) if to_braking[i % n] == 0 else 0.0
    return left[(np.arange(n) + np.round(to_braking / gap).astype(int)) % n]


def attack(ahead: float, v: float, closing: float, to_braking: float, car_length: float, pulled_out: bool,
           later: float = 0.0, lasts_s: float = TOW_LASTS_S, style: DrivingStyle | None = None) -> bool:
    """Whether to leave the slipstream of the car `ahead` m in front now, or to stay out of it: only if that brings the
    car alongside before the corner. `later`: metres that the driver can brake later than the one ahead. `lasts_s`: how long it goes
    on closing once out of the slipstream. Going off line for nothing costs more than waiting."""
    s = style or STANDARD
    in_s, near = to_braking / max(v, 1.0), car_length + FOLLOW_M + s.follow_s * v + PULL_OUT_M
    later = later if pulled_out or in_s < s.late_move_s else 0.0  # until then the slipstream is worth more
    alongside = ahead - max(closing, 0.0) * min(in_s, lasts_s) - later < s.commits_s * v
    return alongside and (pulled_out or ahead < near + PULL_OUT_S * max(closing, 0.0))


def slingshot(ahead: float, v: float, closing: float, more: float, to_braking: float, car_length: float, reach_m: float) -> bool:
    """Whether a driver in the slipstream of the car `ahead` m in front pulls out now: as late as he can, because the slipstream is what
    makes him faster, and only if he is within `reach_m` of it at the braking point. `more`: m/s^2 that he gains on it out of the slipstream."""
    in_s = to_braking / max(v, 1.0)
    due = ahead < car_length + RUN_UP_M + OUT_S * max(closing, 0.0) or in_s < LAST_OUT_S
    return due and ahead - closing * in_s - 0.5 * more * in_s**2 < reach_m


class Boost:
    """The battery for an attack: cars that plan their energy for a race spend more of it close behind a slower one."""

    def __init__(self, sim, style: DrivingStyle | None = None):
        self._sim = sim
        self._style = style or STANDARD
        self._unit = next((e for e in sim.effects if isinstance(e, PowerUnit)), None)
        self.on = np.zeros(sim.n_cars, dtype=bool)
        self.by_hand = np.zeros(sim.n_cars, dtype=bool)  # a person chooses the mode of these

    def use(self, wanted: np.ndarray) -> None:
        if self._unit is None or not self._sim.wearing:
            return
        condition = self._sim.condition
        full = np.array([p.store_capacity for p in condition.car_params])
        wanted = wanted & ~self.by_hand & (condition.state.charge > self._style.boost_least * full)
        for c in np.flatnonzero(wanted != self.on):
            before, after = ("race", "deploy") if wanted[c] else ("deploy", "race")
            switch = self._unit.mode(c)[1] == before  # else a person chose another mode, or the car has no such plan
            if switch:
                self._unit.set_mode(int(c), ers=after)
            self.on[c] = wanted[c] and switch

    def leave(self, c: int, by_hand: bool) -> None:
        """The battery of car `c` goes to a person, out of any attack, or back to its driver."""
        if by_hand and self.on[c]:
            self._unit.set_mode(c, ers="race")
            self.on[c] = False
        self.by_hand[c] = by_hand


def threatened(behind: float, v: float, closing: float, to_braking: float,
               style: DrivingStyle | None = None) -> bool:
    """Whether a car `behind` m back, `closing` m/s faster, is about to attack while one move is still allowed."""
    s = style or STANDARD
    low, high = BEFORE_BRAKING_S
    near = 0 < behind < s.defend_s * v and closing > s.threat_mps
    return near and low * v < to_braking < high * v and behind - closing * to_braking / v < s.alongside_s * v
