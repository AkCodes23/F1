"""Situations that a race of training can begin with, and how much of the driving time each stage of the course gives them.

A minute somewhere in the traffic holds few of the moments that decide races, so from the second stage on a share of the races begins
just before one. The drills (drills.py) examine the same skills, but with starts of their own: here everything is drawn wider, and tyres,
fuel and battery are those of any other run. A car that goes out in the middle joins its race again in the ordinary way.

    MIXES["race"]    attacking and being attacked, side by side, passing out of the slipstream, starts on cold tyres,
                     and a little of being lapped and of team orders
    MIXES["day"]     and pit exits, a stopped car, restarts, more blue flags, slow zones, coming back onto the road
    MIXES["craft"]   and saving or using up the tyres, a flying lap, and fighting a car that still has to stop

All shares, distances and prices are estimates [E] of the training plan. A race has five cars, so a full grid is not among them.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from f1sim.race.pitlane import pit_lane
from f1sim.sim.limits import RUN_OFF_SHARE

from .rules import TAUGHT_PACE
from .tales import ALONE, COLD_C, RUN_S, TYRE_RUN_S

BRAKING_M, SLOWED = 150.0, 30.0     # a braking zone takes off at least so many m/s within this length
EASY = (0.80, 0.92)                 # share of the speed that the place allows
SLOWER = (0.93, 0.98)               # speed of a car that is to be passed, against the usual one
PIT_SPEED, PIT_SIDE_M = (55 / 3.6, 85 / 3.6), 1.5
QUEUE_SPEED, QUEUE_M = (70 / 3.6, 130 / 3.6), (9.0, 16.0)
STOPS_BY, ROOM_M = 25.0, 2.8         # m/s^2 that a car surely brakes with; sideways from which it need not
BESIDE_M, OVERLAP_M = 2.3, 7.0      # two cars nearer than both are in each other's way
SEEN_EARLY_M, MARSHALS_S = 400.0, (1.0, 4.0)     # all cars further away than this from a stopped one; until the flag is out for nearer ones
BLUE_S, BLUE_FREE_S = 1.2, 3.0      # a car that laps another shows it a blue flag from here; from then on it may take so long
ORDER_S, ORDER_FREE_S = 3.0, 10.0   # the same for a team-mate that is to be let by: the pit wall leaves the driver the choice of the place
HELD_UP_COST = 0.02                 # per step after that: 0.4 a second
FREE_PLACE = 0.2                    # what a place is worth when only one of the two still has to stop: it comes or goes by itself
WEAR_PRICE = 3.0                    # wear counts this many times as much when told to save, and as little when told to push


class Start(NamedTuple):
    """Where one car begins. None: the racing line, or a speed that suits the place."""
    s: float
    lateral: float | None = None
    speed: float | None = None
    turned: float = 0.0
    cold: bool = False
    held: bool = False              # stands there for the whole run
    slower: float | None = None     # a rival: its speed against the usual one
    attacks: bool = False           # a rival
    lapped_by: int = -1             # place in the race of the car that laps this one
    must_stop: float | None = None
    lets_by: int = -1               # place in the race of its team-mate behind, which it is told to let by
    keeps: int = 0                  # a rival: it stays on the left (1) or the right (-1) half of the road instead of the racing line


class Moment(NamedTuple):
    name: str
    seconds: float
    place: Callable | None          # (road, rng) gives five starts, the last one of the rival; None: racing.py places them
    alone: bool = False


class Road:
    """Where the straights and the braking zones of a field's circuit are."""

    def __init__(self, field):
        self.sim, self.line = field.sim, field._line
        track = self.sim.tracks[0]
        self.length, self.stations = track.length, track.s
        self.s = np.arange(0.0, self.length, 10.0)
        self.speed = np.array([self.sim.safe_speed(0, s) for s in self.s])
        zone, straight = int(BRAKING_M / 10), 0.6 * self.speed.max()
        around = np.array([np.take(self.speed, range(i - 2 * zone, i + zone), mode="wrap") for i in range(len(self.s))])
        self.braking = self.s[self.speed - around[:, 2 * zone:].min(axis=1) > SLOWED]
        fast = around.min(axis=1) > straight
        self.fast = self.s[fast if fast.any() else self.speed >= np.quantile(self.speed, 0.8)]
        self.pits = pit_lane(track)

    def allows(self, s: float) -> float:
        """m/s, the lower one of the two places around `s`: just before a hairpin 10 m matter."""
        k = int(s % self.length / 10.0)
        return float(min(self.speed[k % len(self.speed)], self.speed[(k + 1) % len(self.speed)]))

    def widths(self, s: float) -> tuple[float, float]:
        return self.sim.tracks[0].widths_at(s % self.length)

    def on_line(self, s: float) -> float:
        return float(self.line[np.searchsorted(self.stations, s % self.length, side="right") - 1])


def _chase(road: Road, rng, **ahead) -> tuple[Start, Start]:
    """(behind, ahead): close together before a braking zone."""
    s = rng.choice(road.braking) - rng.uniform(250, 650)
    speed = rng.uniform(*EASY) * road.allows(s)
    return Start(s, None, speed), Start(s + road.sim.car.length + rng.uniform(0.3, 1.2) * speed, None, speed, **ahead)


def _attack(road, rng):
    """The learner behind a slower rival or in front of one that attacks, and two learners in the same way."""
    if rng.random() < 0.5:
        mine, rival = _chase(road, rng, slower=rng.uniform(*SLOWER))
    else:
        rival, mine = _chase(road, rng)
        rival = rival._replace(attacks=True)
    return [mine, *_chase(road, rng), Start(rng.uniform(0, road.length)), rival]


def _level(road, rng) -> list[Start]:
    s = rng.choice(road.braking) - rng.uniform(80, 250)
    (right, left), speed = road.widths(s), rng.uniform(*EASY) * road.allows(s)
    apart = rng.uniform(1.4, 2.0)
    return [Start(s + rng.uniform(-3.0, 3.0), 0.5 * (left - right) + side, speed) for side in rng.permutation([apart, -apart])]


def _side_by_side(road, rng):
    first = _level(road, rng)
    return [*first, *_level(road, rng), Start(min(car.s for car in first) - rng.uniform(15, 40), None, first[0].speed)]


def _pit_exit(road, rng):
    def join(slow_is_first: bool, s: float, side: float):
        right, left = road.widths(s)
        slow = Start(s, left - PIT_SIDE_M if side > 0 else PIT_SIDE_M - right, rng.uniform(*PIT_SPEED), cold=True)
        speed = rng.uniform(*EASY) * road.allows(s)
        gap = rng.uniform(0, 3.0) * speed
        if abs(road.on_line(s) - slow.lateral) < ROOM_M:    # it has to brake, so it must be able to
            gap = max(gap, max(speed - slow.speed, 0.0) ** 2 / (2 * STOPS_BY) + 5.0)
        quick = Start(s - road.sim.car.length - gap, None, speed)
        return (slow, quick) if slow_is_first else (quick, slow)
    real = (road.pits.exit_s, road.pits.side), (rng.choice(road.fast), rng.choice([-1, 1]))
    here, there = (real[k] for k in rng.permutation(2))
    first, second = join(True, *here)
    third, rival = join(False, *there)
    return [first, second, third, second._replace(s=second.s - rng.uniform(15, 60)), rival]


def _stopped_car(road, rng):
    s = rng.choice(road.fast) if rng.random() < 0.5 else rng.uniform(0, road.length)     # the others also behind bends
    right, left = road.widths(s)
    wreck = Start(s, float(np.clip(road.on_line(s) + rng.choice([0.0, rng.uniform(-4, 4)]), 1.0 - right, left - 1.0)), 0.0, held=True)
    # Half of them know of it early, by a flag; for the others it has only just stopped (MARSHALS_S).
    back = rng.uniform(*((SEEN_EARLY_M + 1, 650) if rng.random() < 0.5 else (180, SEEN_EARLY_M))) + np.append(0.0, np.cumsum(rng.uniform(15, 80, 3)))
    return [*(Start(s - metres) for metres in rng.permutation(back)), wreck]


def _restart(road, rng):
    speed, back = rng.uniform(*QUEUE_SPEED), rng.uniform(10, 60) + np.append(0.0, np.cumsum(rng.uniform(*QUEUE_M, 4)))
    return [Start(-metres, None, speed, cold=True) for metres in rng.permutation(back)]


def _lapping(road, rng):
    """Two learners are about to be lapped by the two others. The rival is a slow car that somebody may meet."""
    def pair(lapper: int):
        s = rng.uniform(0, road.length)
        speed = rng.uniform(*EASY) * road.allows(s)
        return Start(s - road.sim.car.length - rng.uniform(0.6, 2.0) * speed, None, speed), Start(s, None, speed, lapped_by=lapper)
    first, second = pair(0), pair(2)
    return [*first, *second, Start(second[1].s + rng.uniform(60, 150), slower=rng.uniform(*SLOWER))]


def _slow_zone(road, rng):
    s = rng.uniform(0, road.length)
    back = np.append(0.0, np.cumsum(rng.uniform(15, 60, 4)))
    return [Start(s - metres) for metres in rng.permutation(back)]


def _rejoin(road, rng):
    s, side = rng.uniform(0, road.length), rng.choice([-1, 1])
    right, left = road.widths(s)
    beyond = rng.uniform(0.1, 0.6) * max(RUN_OFF_SHARE * (left + right), road.sim.limit_beyond)      # of what ends a run
    lateral = left + beyond if side > 0 else -right - beyond
    back = rng.uniform(100, 280) + np.append(0.0, np.cumsum(rng.uniform(20, 90, 3)))
    return [Start(s, lateral, rng.uniform(5.0, 15.0), rng.uniform(-0.2, 0.2)), *(Start(s - metres) for metres in back)]


def _fight(road, rng):
    """As an attack, but one of each pair still has to stop, so that its place will change by itself."""
    cars = _attack(road, rng)
    for a, b in ((0, 4), (1, 2)):
        stops = rng.permutation([1.0, 0.0])
        cars[a], cars[b] = cars[a]._replace(must_stop=stops[0]), cars[b]._replace(must_stop=stops[1])
    return cars


def _slipstream(road, rng):
    """In the tow of a slower rival on a straight, which keeps to one side of the road; two learners follow each other in the same way."""
    s, side = rng.choice(road.braking) - rng.uniform(350, 700), int(rng.choice([-1, 1]))
    speed = rng.uniform(*EASY) * road.allows(s)
    mine = Start(s, None, speed)
    rival = Start(s + road.sim.car.length + rng.uniform(0.15, 0.6) * speed, None, speed, slower=rng.uniform(*SLOWER), keeps=side)
    return [mine, *_chase(road, rng), Start(rng.uniform(0, road.length)), rival]


def _team_order(road, rng):
    """Two learners are told to let the car behind by, which is their team-mate."""
    pairs = [_chase(road, rng), _chase(road, rng)]
    return [pairs[0][0], pairs[0][1]._replace(lets_by=0), pairs[1][0], pairs[1][1]._replace(lets_by=2), Start(rng.uniform(0, road.length))]


MOMENTS = (Moment("traffic", RUN_S, None), Moment("attack", 40.0, _attack), Moment("side by side", 20.0, _side_by_side),
           Moment("cold grid", RUN_S, None), Moment("pit exit", 20.0, _pit_exit), Moment("stopped car", 20.0, _stopped_car),
           Moment("restart", RUN_S, _restart), Moment("lapping", 30.0, _lapping), Moment("slow zone", 30.0, _slow_zone),
           Moment("rejoining", 20.0, _rejoin), Moment("push or save", TYRE_RUN_S, None, alone=True),
           Moment("flying lap", 120.0, None, alone=True), Moment("when to fight", 40.0, _fight),
           Moment("slipstream", 30.0, _slipstream), Moment("team order", 30.0, _team_order))     # new ones go last, as in drills.py
NAMES = tuple(moment.name for moment in MOMENTS)
FIRST = len(ALONE)                  # their numbers as a kind of start go on where those of tales.py end
GRID, STOPPED, SLOW_ZONE, PUSH, FLYING = (FIRST + NAMES.index(name) for name in ("cold grid", "stopped car", "slow zone", "push or save", "flying lap"))
ALONE_S = 1 / sum(kind.share / kind.seconds for kind in ALONE)     # how long a run alone lasts, by driving time

# Lapping and team orders are here too, or the blue flag and the order would be new to a driver in the third stage.
RACING = {"traffic": 0.11, "slipstream": 0.05, "attack": 0.10, "side by side": 0.10, "cold grid": 0.08, "lapping": 0.03, "team order": 0.03}
DAY = {"pit exit": 0.12, "stopped car": 0.10, "restart": 0.10, "lapping": 0.10, "slow zone": 0.05, "rejoining": 0.03}
CRAFT = {"push or save": 0.20, "flying lap": 0.10, "when to fight": 0.10}
_part = lambda shares, of: {name: share * of / sum(shares.values()) for name, share in shares.items()}
# Shares of the driving time; what is missing to 1 is driving alone as in the first stage. The 10% of runs with varied traits in the
# plan's last stage are not here: only aggression and care for the tyres change what is paid (racing.py).
_sum = lambda *parts: {name: sum(part.get(name, 0.0) for part in parts) for name in dict.fromkeys(name for part in parts for name in part)}
MIXES: dict[str, dict[str, float]] = {
    "race": RACING,
    "day": _sum(_part(RACING, 0.25), DAY),
    "craft": _sum(_part(RACING, 1 / 6), _part(DAY, 1 / 6), CRAFT),
}


class Mix:
    def __init__(self, name: str, field):
        if name not in MIXES:
            raise ValueError(f"no mix {name!r}; there are {', '.join(MIXES)}")
        self.shares, self.craft = MIXES[name], name == "craft"      # whether stops still to make change what a place is worth
        self._field, self._road = field, None

    def draw(self, rng, least_alone: float) -> int | None:
        """A number of a kind of start, None for driving alone. `least_alone`: share of the time, while racing still grows."""
        alone = max(1 - sum(self.shares.values()), least_alone)
        if rng.random() < alone / ALONE_S / (alone / ALONE_S + (1 - alone) * self._often().sum()):
            return None
        often = self._often()
        return FIRST + NAMES.index(list(self.shares)[rng.choice(len(often), p=often / often.sum())])

    def _often(self) -> np.ndarray:
        """Runs a second of driving in company, of each moment: short ones come more often, so that the shares are those of the time."""
        total = sum(self.shares.values())
        return np.array([share / total / MOMENTS[NAMES.index(name)].seconds for name, share in self.shares.items()])

    def starts(self, kind: int, rng) -> list[Start] | None:
        place = MOMENTS[kind - FIRST].place
        if place is None:
            return None
        self._road = road = self._road or Road(self._field)
        for _ in range(20):
            cars = [car._replace(s=car.s % road.length, lateral=road.on_line(car.s) if car.lateral is None else car.lateral) for car in place(road, rng)]
            if _apart(cars, road.length):
                return [car._replace(speed=rng.uniform(*EASY) * road.allows(car.s) if car.speed is None else min(car.speed, EASY[1] * road.allows(car.s)))
                        for car in cars]
        return None                 # a very short circuit: ordinary traffic then


def _apart(cars: list[Start], length: float) -> bool:
    s, lateral = np.array([car.s for car in cars]), np.array([car.lateral for car in cars])
    along = np.abs((s[:, None] - s + length / 2) % length - length / 2)
    near = (along < OVERLAP_M) & (np.abs(lateral[:, None] - lateral) < BESIDE_M)
    return not (near & ~np.eye(len(cars), dtype=bool)).any()


def grip_pace(slower: float) -> float:
    """Pace of a rule driver, which counts in grip, for a share of the usual speed."""
    return TAUGHT_PACE * slower**2


__all__ = ["COLD_C", "MIXES", "MOMENTS", "Mix", "Moment", "NAMES", "Road", "Start"]
