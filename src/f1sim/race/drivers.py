"""Drivers for a race: the expert, plus what it takes to drive among others.

Each driver picks one of three paths (racing line, left half, right half), the share of grip it can count on
in the air behind another car, and the most it may accelerate without running into the car ahead.
Rules, not learning. They go round a wreck, spare a damaged car, and park one that has broken down beside the line.
"""
from __future__ import annotations

import numpy as np

from f1sim.car.params import CARS
from f1sim.sim.dynamics import FORCE
from f1sim.sim.airflow import Airflow
from f1sim.sim.expert import ExpertDriver
from f1sim.sim.hands import LOOSE_REAR, felt_brakes, heavy
from f1sim.sim.limit_plan import edges
from f1sim.sim.practice import World
from f1sim.sim.weather import Sky

from .braking import BrakingRoom
from .closing import Closing
from .easing import EDGE_ROOM_M, Easing, Held, keep_on_road
from .lessons import Lessons
from .overtaking import (AGGRESSIVE, BEFORE_BRAKING_S, FIRST_LAP_S, HELPED_MPS, LEAVE_ROOM_S, STANDARD,
                         TOW_LASTS_S, Boost, Corners, DrivingStyle, Trail, attack, follow, threatened)
from .paths import GRIP_LEVELS, LEFT, LINE, RIGHT, STEP_M, WET_LEVELS, paths_for
from .race import Race
from .saving import Saving, metres_to_braking
from .wake import _decay
from .wind_sense import grip_in_wind

OVERLAP_M, NEARLY_M = 6.0, 11.0        # along the road: beside, and beside if it is also on other ground
CALM_BEND, CALM_BRAKE = 0.5, 8.0       # share of grip in a bend and m/s^2 of braking up to which a path is changed
IN_WAY_M = 2.3             # closer sideways than this, a car ahead blocks the way
PASS_WITHIN_S = 0.8        # s behind: near enough to think of a pass (race/overtaking.py says when)
STEADY_MPS, STEADY_GRIP = 60.0, 0.85   # changing path takes no care with the throttle above both [E]
CLOSING = 1.0              # ...and this much faster (m/s), or stuck behind a slower driver
FASTER = 0.015             # share of grip by which a driver must be better to try without closing yet
MOVE_S = 0.7               # s that a car needs to be out of the one ahead's way [E]
CLEAR_S = 1.5              # s to the car ahead from which a lap time is a driver's own [E]
SLIDE = 0.14               # sideways speed as a share of the speed (8 degrees): the car got away [E]
SETTLED_S = 1.0            # s before a braking point by which a move has to have begun [E]
MEET_BEFORE_S = 1.5        # ...from this long before a braking point: elsewhere there is time to sort it out [E]
MEET_S = np.linspace(0.2, 1.4, 5)      # s ahead at which a driver checks that its path stays clear of another car's [E]
REACH_SHARE = 0.85         # share of the grip that a change of path may ask for, the bend of the new path included [E]
ALONGSIDE_M, SIDE_ROOM_M = 1.5, 2.7    # sideways from which a car is alongside, and what two cars leave between their middles [E]
BESIDE_S = np.array([0.0, 0.3, 0.6, 0.9])   # s ahead at which a driver checks that [E]
STRAIGHT, STRAIGHT_S = 0.004, 1.0      # 1/m: a pass starts only if the road bends less for this long
SEE_S = 3.0
GAP_M, GAP_S = 2.0, 0.15   # nose to tail when following
KEEP_GAP, KEEP_SPEED = 1.5, 2.5        # 1/s^2 and 1/s: how firmly gap and speed difference are corrected
TIGHT_M = 1.0              # nearer than this, beyond GAP_M, the distance counts and not the time
SURE_BRAKES = 0.6          # share of full braking a driver counts on behind another car
WET_JUDGED_AT = 60.0       # m/s: the speed for which a driver judges a wet road
TRUST_PER_S = 0.02         # grip a driver dares to add each second as the road improves
PIT_BRAKING = 15.0         # m/s^2: brake for the pit lane when this much is needed
PIT_SIDE_M = 400.0         # m before the pit entry from which a car that was called in keeps to the side of the lane [E]
STOP_SHORT_M = 14.0        # room to steer round a stranded car when stopping behind it
CREEP = 4.0                # m/s past it
PARK = -4.0                # m/s^2 for a car that has broken down
PACE_MEAN, PACE_SPREAD = 0.97, 0.015   # drivers' share of the expert's grip


class RaceDrivers:
    """Drives the whole field. `pace` is the share of the expert's grip each driver uses, by default mixed. `fast`: on the
    racing line of least lap time (track/fast_line.py)."""

    def __init__(self, race: Race, pace: np.ndarray | None = None, saving: Saving | None = None,
                 fast: bool = False, aggressive: bool = False):
        self.race = race
        self._style: DrivingStyle = AGGRESSIVE if aggressive else STANDARD
        n = race.sim.n_cars
        self._sky = next((e for e in race.sim.effects if isinstance(e, Sky)), None)
        self._levels = GRIP_LEVELS if self._sky is None and race.damage is None else WET_LEVELS
        self.paths = paths_for(race.sim.names[0], race.sim.car, self._levels, fast, World.of(race.sim))
        self.felt = np.ones(n)  # share of the usual grip each driver counts on in this weather
        self.expert = ExpertDriver(race.sim, levels=self.paths.plans)
        self.expert.releases_brakes = any(isinstance(e, Airflow) for e in race.sim.effects)
        drawn = np.random.default_rng(race.seed).normal(PACE_MEAN, self._style.pace_spread, n).clip(0.92, 1.0)
        self.pace = drawn if pace is None else np.asarray(pace, dtype=float)
        self._easing = Easing(n)
        self._in_lane = np.zeros(n, dtype=bool)  # in the pit lane a step ago
        self._kept, self._held = edges(race.sim.roads[0], race.sim.car, race.sim.runoff is not None) if self.expert.hands else None, Held(n)
        self._shift = self._shifts() if self.expert.releases_brakes else None
        self._trail = Trail(n, self.paths.length)
        self._corners = Corners(self.expert.plans[LINE], self.expert._bend[LINE, :self.expert._n[LINE]], self.paths.length)
        old = race.sim.car is CARS["f1-2025"]  # trained drivers and their results belong to it: unchanged
        self._room = None if old else BrakingRoom(race, self.expert, self._corners, GAP_S)
        self._closing = None if old else Closing(self)
        self.lessons = Lessons(n, self._corners.starts, self.paths.length) if len(self._corners.starts) > 1 else None
        self._defends = np.zeros(n, dtype=np.int64)  # the path a car took to defend, until the corner is behind it
        self._boost, self._chasing = Boost(race.sim, self._style), np.zeros(n, dtype=bool)
        self._attacks = np.zeros(n, dtype=bool)  # out of the slipstream beside a slower car
        self._luck, self._alert = np.random.default_rng([race.seed, 1]), np.ones(n, dtype=bool)
        middle = 0.5 * (race.sim.left - race.sim.right)
        self.expert.path[:] = np.where(race.sim.lateral > middle, LEFT, RIGHT)  # off the grid in two columns
        self.saving = saving
        self._to_braking = [metres_to_braking(p.accel, p.line.length / len(p.accel)) for p in self.expert.plans] if saving else []
        self._airflow = next((e for e in race.sim.effects if isinstance(e, Airflow)), None)
        self._wind, self._wind_grip = None, None  # the weather that the second one was worked out for
        self._dirty = _decay(race.wake.downforce_loss_10m, race.wake.downforce_loss_20m)

    def act(self) -> np.ndarray:
        sim, expert, race = self.race.sim, self.expert, self.race
        length = self.paths.length
        ahead = (sim.s[None, :] - sim.s[:, None] + length / 2) % length - length / 2  # [me, other]
        there = ~race.absent
        self._stranded, self._parking = race.stranded, race.trouble.broken_down
        expert.trust[:] = self._feel()
        if self.lessons:
            self.lessons.update(race.t, sim.s, self._undisturbed(ahead), self._sliding())
        pace = np.minimum(self.pace * (1 + self.lessons.now()), np.maximum(self.pace, 1.0)) if self.lessons else self.pace
        grip = pace * GRIP_LEVELS[0] * self.felt * self._windy()
        if self.saving:
            self.saving.update()
            grip = grip * self.saving.grip
        self._trail.update(race.t, sim.s, sim.v, sim.force[:, FORCE["ax"]])
        v = np.maximum(sim.v, 1.0)
        self._calm = ((np.abs(sim.force[:, FORCE["ay"]]) < CALM_BEND * self.felt * sim.car.grip(v))
                      & (sim.force[:, FORCE["ax"]] > -CALM_BRAKE - sim.car.drag_force(v) / sim.car.mass))
        path = expert.path.copy()
        self._attacked = self._attacks.copy()  # as everybody could see it a moment ago
        self._chasing[:] = self._attacks[:] = False
        for c in np.flatnonzero(race.running):
            others = np.flatnonzero(there & (np.abs(ahead[c]) < max(SEE_S * sim.v[c], 30.0)))
            others = others[others != c]
            expert.path[c] = self._within_reach(c, self._choose(c, others, ahead[c]), others)
            expert.most_accel[c] = min(self._follow(c, others, ahead[c]), self._pit_entry(c), self._lift(c),
                                       PARK if self._parking[c] else np.inf)
            grip[c] *= self._air(c, others, ahead[c]) * (self._style.dare if self._chasing[c] or self._attacks[c] else 1.0)
        self._boost.use(self._chasing)
        expert.brakes = self._brakes()
        moved = (expert.path != path) | self._rejoining()
        if moved.any():
            self._easing.start(moved, *expert.beside_path(), self.felt * sim.car.grip(v))
        steady = (v > STEADY_MPS) & (self.felt > STEADY_GRIP)  # the engine is the limit there, not the tyres
        expert.throttle = np.where(steady, 1.0, self._easing.throttle)
        expert.aside = self._easing.step(sim.dt)
        self._keep_on_road(v)
        levels = np.arange(len(self._levels))
        expert.level = np.interp(-grip, -np.array(self._levels), levels)
        return expert.act()

    def _undisturbed(self, ahead: np.ndarray) -> np.ndarray:
        """Cars whose time now tells something about their driving: on the racing line, with nobody near in front."""
        race, sim = self.race, self.race.sim
        near = (ahead > 0) & (ahead < CLEAR_S * np.maximum(sim.v, 10.0)[:, None]) & ~race.absent[None, :]
        free = race.running & ~sim.held & ~near.any(axis=1) & (self.expert.path == LINE)
        return free if race.pits is None else free & (race.pits.calls < 0)

    def _sliding(self) -> np.ndarray:
        sim = self.race.sim
        return sim.off | (np.abs(sim.vy) > SLIDE * np.maximum(sim.v, 10.0))

    def _feel(self) -> np.ndarray:
        """Grip of road, tyres, a damaged car and one heavy with fuel as the driver judges it: a loss counts at once,
        confidence returns slowly."""
        sim = self.race.sim
        if self._sky is None and sim.condition is None and self.race.damage is None:
            return self.felt
        now = np.ones(sim.n_cars) if self._sky is None else self._sky.grip_at_speed(sim, WET_JUDGED_AT)
        if sim.condition is not None:
            out = sim.condition.outputs
            rear = out.grip_rear
            if self.expert.releases_brakes:  # the corrected car, after the training round of 2026-12-21
                rear = rear - LOOSE_REAR * np.maximum(out.grip_front - rear, 0.0)
            now = now * np.minimum(out.grip_front, rear) * heavy(sim)
        if self.race.damage is not None:
            now = now * self.race.trouble.grip()
        self.felt = np.minimum(np.minimum(now, 1.0), self.felt + TRUST_PER_S * sim.dt)
        return self.felt

    def _brakes(self) -> np.ndarray:
        sim = self.race.sim
        return np.ones(sim.n_cars) if sim.condition is None or not self.expert.releases_brakes else felt_brakes(sim)

    def _rejoining(self) -> np.ndarray:
        """Cars that have just left the pit lane, beside their path: they move over to it as to a new one."""
        if self.race.pits is None or not self.expert.releases_brakes:
            return np.zeros(self.race.sim.n_cars, dtype=bool)
        left = self._in_lane & ~self.race.pits.inside
        self._in_lane = self.race.pits.inside.copy()
        return left

    def _keep_on_road(self, v: np.ndarray) -> None:
        """Moves the cars away from edges where a wheel would leave the road: the racing line runs along them, with or
        without a kerb, and a pit lane may end beside the next apex."""
        sim, expert = self.race.sim, self.expert
        if not expert.releases_brakes:
            return
        shift, slope, bend = self._shift[:, expert.path, (sim.s / STEP_M).astype(int) % self._shift.shape[2]]
        expert.aside = expert.aside + np.array([shift, slope * v, bend * v**2])
        path = self.paths.lateral(expert.path, sim.s)
        if self._kept is not None:
            left, right = (k[sim.near] for k in self._kept)
            low, high = np.minimum(right - sim.right - path, shift), np.maximum(sim.left - left - path, shift)
            wanted = np.clip(expert.aside[0] + self._beside(), low, high)
            expert.aside[:2] += self._held.step(expert.aside[0], wanted, wanted, sim.dt)
            return
        expert.aside[0] = np.clip(expert.aside[0], np.minimum(EDGE_ROOM_M - sim.right - path, shift),
                                  np.maximum(sim.left - EDGE_ROOM_M - path, shift))

    def _beside(self) -> np.ndarray:
        """m to the left that each car moves over for one alongside, where their paths come too near each other shortly. The
        racing line uses all of the road, and in a braking zone or a bend it is too late for another path."""
        sim, race, path = self.race.sim, self.race, self.expert.path
        length, move = self.paths.length, np.zeros(self.race.sim.n_cars)
        on = np.flatnonzero(race.running & ~race.absent & ~sim.held)
        for i, c in enumerate(on):
            for o in on[i + 1:]:
                ahead = (sim.s[o] - sim.s[c] + length / 2) % length - length / 2
                apart = sim.lateral[o] - sim.lateral[c]
                if abs(ahead) > OVERLAP_M + 1.0 or abs(apart) < ALONGSIDE_M:
                    continue
                side = np.sign(apart)
                goes = lambda k: self.paths.lateral(path[k], sim.s[k] + BESIDE_S * max(sim.v[k], 0.0)) + self.expert.aside[0, k]
                short = SIDE_ROOM_M - float((side * (goes(o) - goes(c))).min())
                if short > 0:
                    move[c] -= 0.5 * side * short
                    move[o] += 0.5 * side * short
        return move

    def _shifts(self) -> np.ndarray:
        """(3, paths, stations every STEP_M): `keep_on_road` for each path."""
        sim = self.race.sim
        track, kerb = sim.tracks[0], sim.roads[0].kerb
        at = np.arange(0.0, track.length, STEP_M)
        left, right = (np.interp(at, track.s, w, period=track.length) for w in (track.w_left, track.w_right))
        near = np.round(at / track.length * len(track.s)).astype(int) % len(track.s)
        places = [self.paths.lateral(path, at) for path in (LINE, LEFT, RIGHT)]
        kept = None if self._kept is None else [k[near] for k in self._kept]
        return np.stack([keep_on_road(place, left, right, kerb[near], STEP_M, kept) for place in places], axis=1)

    def _windy(self) -> np.ndarray | float:
        """Share of the grip each car may count on over the next corner, with the wind there."""
        if self._sky is None or self._airflow is None:
            return 1.0
        if self._sky.weather is not self._wind:
            sim, plan = self.race.sim, self.expert.plans[LINE]
            speeds = np.interp(sim.tracks[0].s, plan.line.station_s, self.expert._speeds[0][LINE, :len(plan.line.station_s)])
            self._wind, self._wind_grip = self._sky.weather, grip_in_wind(sim, speeds, self._sky.weather, self._airflow.params)
        return self._wind_grip[self.race.sim.near]

    def _lift(self, c: int) -> float:
        """What a car that saves fuel slows down with, off the throttle, shortly before a braking point."""
        if self.saving is None or self.saving.fuel[c] == 0:
            return np.inf
        sim, plan = self.race.sim, self.expert.plans[self.expert.path[c]]
        here = np.searchsorted(plan.line.station_s, sim.s[c]) % len(plan.accel)
        v = max(sim.v[c], 1.0)
        if not self.saving.coasting(v, self._to_braking[self.expert.path[c]][here])[c]:
            return np.inf
        return float(-sim.car.drag_force(v) / sim.car.mass - 9.81 * np.sin(plan.slope[here]))

    def _pit_entry(self, c: int) -> float:
        """Highest acceleration with which a car that has been called in reaches the pit lane slowly enough."""
        if self.race.pits is None:
            return np.inf
        gap, allowed = self.race.pits.speed_cap(c)
        v = self.race.sim.v[c]
        if not np.isfinite(gap) or v <= allowed:
            return np.inf if not np.isfinite(gap) or v < allowed - 2.0 or gap > 2 * v else 0.0
        needed = (v**2 - allowed**2) / (2 * max(gap, 1.0))
        return -needed if needed > PIT_BRAKING else np.inf

    def _choose(self, c: int, others: np.ndarray, ahead: np.ndarray) -> int:
        """The path to take now. It only changes while the tyres have grip to spare, as before a braking zone."""
        wanted = self._wanted(c, others, ahead)
        if not self._calm[c] or self._closing is not None and self._closing.stays(c, others, ahead, wanted):
            return self.expert.path[c]
        return wanted

    def _within_reach(self, c: int, wanted: int, others: np.ndarray) -> int:
        """`wanted`, or the present path while moving over would take more grip than there is: where a corner sweeps the
        paths apart, a car that aims at another one runs wide of both (Imola, s 2540 and s 3600)."""
        sim, now = self.race.sim, self.expert.path[c]
        if self._kept is None or wanted == now or self._stranded[others].any():
            return wanted
        s, v = sim.s[c], max(sim.v[c], 1.0)
        slope = np.diff(self.paths.lateral(wanted, s + np.array([-STEP_M, STEP_M])))[0] / (2 * STEP_M)
        drift = v * (np.sin(sim.heading[c] - sim._theta[sim.track_id[c], sim.near[c]]) - slope)
        grip = self.felt[c] * float(sim.car.grip(v))
        push, times = self._easing.push(sim.lateral[c] - float(self.paths.lateral(wanted, s)), drift, grip)
        plan = self.expert.plans[wanted]
        at = np.searchsorted(plan.line.station_s, (s + v * times) % self.paths.length) % len(plan.speed)
        return wanted if (np.abs(push + v**2 * plan.line.curvature[at]) < REACH_SHARE * grip).all() else now

    def _for_pits(self, c: int) -> bool:
        """Called in and near the entry: on the far side of the road the lane would sweep it across the track."""
        return self.race.pits is not None and self.race.pits.speed_cap(c)[0] < PIT_SIDE_M

    def _wanted(self, c: int, others: np.ndarray, ahead: np.ndarray) -> int:
        sim, path = self.race.sim, self.expert.path
        now = path[c]
        beside = [o for o in others if not self._stranded[o] and (abs(ahead[o]) < OVERLAP_M
                  or abs(ahead[o]) < NEARLY_M and abs(sim.lateral[o] - sim.lateral[c]) > IN_WAY_M and not self._in_line(c, o))]
        if beside:
            left = sum(sim.lateral[o] > sim.lateral[c] for o in beside)
            return RIGHT if left == len(beside) else LEFT if left == 0 else now
        if self._parking[c]:
            return LEFT if sim.lateral[c] > 0.5 * (sim.left[c] - sim.right[c]) else RIGHT
        if self._for_pits(c):
            return LEFT if self.race.pits.lane.side > 0 else RIGHT
        wrecks = [o for o in others if self._stranded[o] and ahead[o] > -OVERLAP_M]
        if wrecks:  # one after the other: there may be no path that is clear of all
            nearest = min(ahead[o] for o in wrecks)
            return self._round(now, [o for o in wrecks if ahead[o] < nearest + OVERLAP_M])
        if self._closing is not None and self.race.pits is not None and self._closing.creeps(c):  # off the line, all the way to the pits
            return LEFT if self.race.pits.lane.side > 0 else RIGHT
        st = self._style
        front = [o for o in others if 0 < ahead[o] < max(25.0, st.pass_within_s * sim.v[c])
                 and abs(sim.lateral[o] - self.paths.lateral(LINE, sim.s[o])) < IN_WAY_M]
        if not front:
            return self._guard(c, others, ahead)
        leader = min(front, key=lambda o: ahead[o])
        faster = (sim.v[c] - sim.v[leader] > st.closing or self.pace[c] - self.pace[leader] > st.faster
                  or sim.v[leader] < 0.5 * sim.v[c])
        if not faster:
            return self._guard(c, others, ahead)
        to_braking, turn = self._corners.ahead_of(sim.s[c])
        closing = sim.v[c] - sim.v[leader]
        self._chasing[c] = ahead[leader] < st.boost_s * sim.v[c] and to_braking > BEFORE_BRAKING_S[0] * sim.v[c]
        gains = closing > 0
        helped = sim.drs[c] or self._boost.on[c]
        if helped:  # held back by the car ahead it does not show yet
            closing = max(closing, HELPED_MPS)
        later = max(self.pace[c] - self.pace[leader], 0.0) * self._corners.braking_m(sim.s[c])  # more grip brakes later
        go = attack(ahead[leader], sim.v[c], closing, to_braking, sim.car.length, now != LINE, later,
                    np.inf if helped else TOW_LASTS_S, style=st)
        if now == LINE and to_braking < SETTLED_S * sim.v[c]:  # too late to be settled on another path when braking
            return LINE
        side = self._side(c, leader, to_braking, turn) if go and now == LINE else now
        if not go or side == LINE or now == LINE and not (gains and self._straight(c)):
            return LINE
        self._attacks[c] = True
        return now if now != LINE else side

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
        soon = self._corners.ahead_of(sim.s[c])[0] < MEET_BEFORE_S * sim.v[c]
        if self._stranded[o] or path[c] == path[o] or not soon:
            return False
        places = sim.s[o] + MEET_S * max(sim.v[c], 0.0)
        return bool((np.abs(self.paths.lateral(path[c], places) - self.paths.lateral(path[o], places)) < IN_WAY_M).any())

    def _in_line(self, c: int, o: int) -> bool:
        """Both on the racing line, one behind the other: in a hairpin that too puts them on different ground."""
        sim = self.race.sim
        return all(abs(sim.lateral[k] - self.paths.lateral(LINE, sim.s[k])) < IN_WAY_M for k in (c, o))

    def _round(self, now: int, wrecks: list[int]) -> int:
        """The path that keeps furthest from stranded cars; the present one if it is clear of them."""
        room = {path: min(abs(self.race.sim.lateral[o] - self.paths.lateral(path, self.race.sim.s[o])) for o in wrecks)
                for path in (LINE, LEFT, RIGHT)}
        return now if room[now] > IN_WAY_M else max(room, key=room.get)

    def _straight(self, c: int, seconds: float = STRAIGHT_S) -> bool:
        expert = self.expert
        steps = int(seconds * max(self.race.sim.v[c], 0.0) / expert._gap[LINE]) + 1
        here = np.searchsorted(expert.plans[LINE].line.station_s, self.race.sim.s[c])
        return bool(np.abs(expert._bend[LINE, (here + np.arange(steps)) % expert._n[LINE]]).max() < STRAIGHT)

    def _follow(self, c: int, others: np.ndarray, ahead: np.ndarray) -> float:
        """Highest acceleration that keeps a safe gap to every car in this car's way."""
        sim, path = self.race.sim, self.expert.path[c]
        near = (self._style.chase_s if self._chasing[c] else self._style.follow_s) + FIRST_LAP_S * (self.race.laps_done[c] < 1)
        v, brakes = sim.v[c], SURE_BRAKES * float(sim.car._at("stop", max(sim.v[c], 1.0)))
        most = np.inf
        for o in others:
            now = abs(sim.lateral[o] - sim.lateral[c]) < IN_WAY_M
            later = abs(sim.lateral[o] - self.paths.lateral(path, sim.s[o])) < IN_WAY_M or self._meet(c, o)
            gap = ahead[o] - sim.car.length - GAP_M
            later = later or self._closing is not None and self._closing.meets(c, o, gap)
            if ahead[o] <= 0 or not now and (gap < 0 or not later):
                continue
            if self._stranded[o]:
                gap -= STOP_SHORT_M - GAP_M
                if not later and v < CREEP:  # steering round it
                    most = min(most, KEEP_SPEED * (CREEP - v))
                    continue
            closing, its = v - sim.v[o], sim.force[o, FORCE["ax"]]
            kept = None if self._stranded[o] else follow(self._trail, self.race.t, o, sim.s[c], v,
                                                                 sim.car.length, near)
            by_distance = its + KEEP_GAP * (gap - GAP_S * v) - KEEP_SPEED * closing
            if kept is None:
                kept = by_distance
            elif gap < TIGHT_M:
                kept = min(kept, by_distance)
            elif closing < self._style.closing:  # it is getting away, as at the start: no need to be as slow as it was here
                kept = max(kept, by_distance)
            most = min(most, kept)
            if self._room is not None and not self._stranded[o]:  # room to brake behind it for the next corner
                most = min(most, self._room.most(c, o, gap, self.felt))
            if closing > 0 and closing**2 > brakes * gap:  # brake now, or it will take more than half the brakes
                most = min(most, min(its, 0.0) - closing**2 / (2 * max(gap, 0.5)))
        return most

    def _air(self, c: int, others: np.ndarray, ahead: np.ndarray) -> float:
        """Share of grip left behind the nearest car ahead, judged at the distance there will be in the next corner."""
        sim, expert = self.race.sim, self.expert
        front = [ahead[o] for o in others if ahead[o] > sim.car.length]
        if not front:
            return 1.0
        here = np.searchsorted(expert.plans[LINE].line.station_s, sim.s[c])
        steps = int(2.0 * max(sim.v[c], 0.0) / expert._gap[LINE]) + 1
        slowest = expert._speeds[0][LINE, (here + np.arange(steps)) % expert._n[LINE]].min()
        gap = max(min(front) * min(slowest / max(sim.v[c], 1.0), 1.0), sim.car.length)
        start, rate = self._dirty
        lost = start * np.exp(-rate * gap)
        lift = 0.5 * 1.2 * sim.car.lift_area * slowest**2
        return 1.0 - lost * lift / (lift + 9.81 * sim.car.mass)
