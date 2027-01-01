"""Drivers for a race: the expert, plus what it takes to drive among others.

Each driver picks one of three paths (racing line, left half, right half), the share of grip it can count on
in the air behind another car, and the most it may accelerate without running into the car ahead.
Rules, not learning. They go round a wreck, spare a damaged car, and park one that has broken down beside the line.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace

import numpy as np

from f1sim.car.params import CARS
from f1sim.sim.dynamics import FORCE
from f1sim.sim.airflow import Airflow
from f1sim.sim.expert import ExpertDriver
from f1sim.sim.hands import LOOSE_REAR, felt_brakes, heavy, in_this_air
from f1sim.sim.limit_plan import edges, is_sharp
from f1sim.sim.practice import World
from f1sim.sim.weather import Sky

from .battery import BatteryUse
from .braking import OWN_BRAKES, BrakingRoom, slowest
from .closing import Closing
from .easing import EDGE_ROOM_M, Easing, Held, keep_on_road
from .foresight import Foresight
from .lessons import Lessons
from .overtaking import AGGRESSIVE, FIRST_LAP_S, FOLLOW_M, RUN_BRAKES, RUN_UP_M, STANDARD, Boost, Corners, DrivingStyle, Trail, follow
from .path_choice import IN_WAY_M, PathChoice
from .paths import GRIP_LEVELS, LEFT, LINE, RIGHT, STEP_M, WET_LEVELS, paths_for
from .race import Race
from .room import beside, within_reach
from .saving import Saving, metres_to_braking
from .wake import WAKE_HALF_WIDTH_M, WAKE_SPREAD, _decay
from .wind_sense import grip_in_wind

CALM_BEND, CALM_BRAKE = 0.5, 8.0       # share of grip in a bend and m/s^2 of braking up to which a path is changed
STEADY_MPS, STEADY_GRIP = 60.0, 0.85   # changing path takes no care with the throttle above both [E]
# share of `commits_s` up to which the driver of the corrected car still dives. With all of it (0.26 s, 22 m at 83 m/s) it was not
# beside the other in the corner, only on a worse line: 13 tries in 4 laps at Spielberg, none good, though 2 s a lap faster [E]
COMMITS = 0.62
CLEAR_S = 1.5              # s to the car ahead from which a lap time is a driver's own [E]
SLIDE = 0.14               # sideways speed as a share of the speed (8 degrees): the car got away [E]
OUTSIDE_M = 0.5           # m past the line from which a car is on its way back, not one that keeps to the road [E]
SEE_S = 3.0
GAP_M, GAP_S = 2.0, 0.15   # nose to tail when following
KEEP_GAP, KEEP_SPEED = 1.5, 2.5        # 1/s^2 and 1/s: how firmly gap and speed difference are corrected
DUEL_S, DUEL_M = 0.10, 3.5  # s and m behind a car that has nobody close in front: as near as it gets in a slow corner [E]
QUEUE_S = 1.0              # s to the next car from which one is in a queue [E]
DRIVES_ON = 0.6            # share of the corner's speed that a car outside a queue is sure to go on with [E]
PAST_BEST, STRAIGHT_BEND = 0.10, 0.004     # rad of slip from which the front tyres give no more [E], and 1/m below which a road is no bend
WIDE_M, WIDE_SEEN_S = 0.6, 0.2             # m outside its path from which a driver lifts, and s ahead that he looks for the bend [E]
WIDE_LIFTS, WIDE_MOST = 4.0, 8.0           # m/s^2 per m further out, and at most [E]
YIELDS_M, YIELD_S, YIELD_MPS = 1.5, 1.0, 2.0   # m behind from which the one behind lifts where two ways join, s ahead that he sees it, m/s that he drops [E]
BRAKES_HARD, TURNS_MOST = 0.5, 0.93        # share of the brakes from which the wheel is held short of where the front tyres give no more, and that share of their grip [E]
FLAT_TURNS = 15.0          # m/s below which a car on a flat tyre turns in all the same [E]
RUNS_ON, RUNS_ON_S = 1.2, 1.5   # times the grip that a flat tyre leaves, needed for a bend, from which the driver goes straight on, and s to the car he would hit [E]
DRIFTS_M, DRIFTS_FROM = 0.35, 0.3          # m that a car comes to lie outside its line while it brakes harder than this share [M]
SEEN_M = 30.0              # m to the next car within which a driver goes by what he sees and not by metres of the road [E]
IN_BEND = 0.9              # share of the brakes left by turning below which a car is in a bend [E]
JOIN_S = 5.0               # s ahead at which a car on the line sees that one on the inside comes back to it [E]
TIGHT_M = 1.0              # nearer than this, beyond GAP_M, the distance counts and not the time
SURE_BRAKES = 0.6          # share of full braking a driver counts on behind another car
WET_JUDGED_AT = 60.0       # m/s: the speed for which a driver judges a wet road
TRUST_PER_S = 0.02         # grip a driver dares to add each second as the road improves
EDGE_SEEN_S, EDGE_LOOKS = 1.5, 10   # s ahead that a driver beside his path looks at the edge, and in how many places [E]
SWEPT_LOOK_M, RETURNS = 80.0, 0.11      # m of the road ahead, and m that `f1-2025` comes nearer to its line per m (Miami) [M]
JOINING_CARE, JOINED_M = 0.80, 1.0      # share of the grip used until this near the line: from the pits a bend is tighter [E]
PIT_BRAKING = 15.0         # m/s^2: brake for the pit lane when this much is needed
STOP_SHORT_M = 14.0        # room to steer round a stranded car when stopping behind it
CREEP = 4.0                # m/s past it
PARK = -4.0                # m/s^2 for a car that has broken down
PACE_MEAN, PACE_SPREAD = 0.97, 0.015   # drivers' share of the expert's grip
COASTS_FROM = 0.7          # share of the planned speed below which nobody lifts to save fuel; `f1-2025` still does [E]
LINE_AIR_STEP = 0.05       # lines and practice, minutes of work each, are shared by days whose air differs by less [E]


class RaceDrivers(PathChoice):
    """Drives the whole field. `pace` is the share of the expert's grip each driver uses, by default mixed. `fast`: on the
    racing line of least lap time (track/fast_line.py)."""

    def __init__(self, race: Race, pace: np.ndarray | None = None, saving: Saving | None = None,
                 fast: bool = False, aggressive: bool = False):
        self.race = race
        self._style: DrivingStyle = AGGRESSIVE if aggressive else STANDARD
        n = race.sim.n_cars
        self._sky = next((e for e in race.sim.effects if isinstance(e, Sky)), None)
        self._levels = GRIP_LEVELS if self._sky is None and race.damage is None else WET_LEVELS
        car = in_this_air(race.sim, LINE_AIR_STEP) if is_sharp(race.sim.car) else race.sim.car
        self.paths = paths_for(race.sim.names[0], car, self._levels, fast, World.of(race.sim))
        self.felt = np.ones(n)  # share of the usual grip each driver counts on in this weather
        self.expert = ExpertDriver(race.sim, levels=self.paths.plans)
        self._dives = replace(self._style, commits_s=COMMITS * self._style.commits_s) if self.expert.hands else self._style
        self.expert.releases_brakes = any(isinstance(e, Airflow) for e in race.sim.effects)
        drawn = np.random.default_rng(race.seed).normal(PACE_MEAN, self._style.pace_spread, n).clip(0.92, 1.0)
        self.pace = drawn if pace is None else np.asarray(pace, dtype=float)
        self._easing = Easing(n)
        self._first_lap = race.laps_done < 1
        self._in_lane = np.zeros(n, dtype=bool)  # in the pit lane a step ago
        self._joining = np.zeros(n, dtype=bool)  # out of it, and not on the line yet
        self._kept, self._held = edges(race.sim.roads[0], race.sim.car, race.sim.runoff is not None) if self.expert.hands else None, Held(n)
        self._shift = self._shifts() if self.expert.releases_brakes else None
        self._trail = Trail(n, self.paths.length)
        # in rising order: the first point of a path may lie just before the finish line, and np.interp then gives one value everywhere
        self._bends = [(np.array(at)[order], bend[:len(at)][order]) for at, bend in zip(self.expert.stations, self.expert._bend) for order in [np.argsort(at)]]
        self._corners = Corners(self.expert.plans[LINE], self.expert._bend[LINE, :self.expert._n[LINE]], self.paths.length)
        old = race.sim.car is CARS["f1-2025"]  # trained drivers and their results belong to it: unchanged
        self._room = None if old else BrakingRoom(race, self.expert, self._corners, GAP_S)
        self._closing = None if old else Closing(self)
        self.lessons = Lessons(n, self._corners.starts, self.paths.length) if len(self._corners.starts) > 1 else None
        self._defends = np.zeros(n, dtype=np.int64)  # the path a car took to defend, until the corner is behind it
        self.boost, self._chasing = Boost(race.sim, self._style), np.zeros(n, dtype=bool)
        self._battery = BatteryUse(race) if self.expert.hands else None
        self._foresight = Foresight(n, self._corners.starts, self.paths.length) if self.expert.hands and len(self._corners.starts) > 1 else None
        self._stranded, self._parking = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        self._attacks = np.zeros(n, dtype=bool)  # out of the slipstream beside a slower car
        self._dive, self._braked = np.full(n, -1), np.zeros(n, dtype=bool)   # the car that is attacked into the next corner, and whether that has begun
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
        self._stranded, self._parking, self._first_lap = race.stranded, race.trouble.broken_down, race.laps_done < 1
        expert.trust[:] = self._feel()
        if self.lessons:
            self.lessons.update(race.t, sim.s, self._undisturbed(ahead), self._sliding())
        pace = np.minimum(self.pace * (1 + self.lessons.now()), np.maximum(self.pace, 1.0)) if self.lessons else self.pace
        grip = pace * GRIP_LEVELS[0] * self.felt * self._windy()
        if self._foresight:
            self._foresight.update(sim.s, self.felt, self._in_lane)
            grip = grip * self._foresight.share(sim.s, np.maximum(sim.v, 1.0), self.felt)
        if self.saving:
            self.saving.update()
            grip = grip * self.saving.grip
        self._trail.update(race.t, sim.s, sim.v, sim.force[:, FORCE["ax"]])
        v = np.maximum(sim.v, 1.0)
        self._calm = ((np.abs(sim.force[:, FORCE["ay"]]) < CALM_BEND * self.felt * sim.car.grip(v))
                      & (sim.force[:, FORCE["ax"]] > -CALM_BRAKE - sim.car.drag_force(v) / sim.car.mass))
        path = expert.path.copy()
        if self._battery:
            self._front, self._side_by = self._seen()
        self._attacked = self._attacks.copy()  # as everybody could see it a moment ago
        self._chasing[:] = self._attacks[:] = False
        for c in np.flatnonzero(race.running):
            others = np.flatnonzero(there & (np.abs(ahead[c]) < max(SEE_S * sim.v[c], 30.0)))
            others = others[others != c]
            expert.path[c] = within_reach(self, c, self._choose(c, others, ahead[c]), others)
            expert.most_accel[c] = min(self._follow(c, others, ahead[c]), self._pit_entry(c), self._lift(c),
                                       PARK if self._parking[c] else np.inf,
                                       np.inf if self._closing is None else self._closing.nurses(c))
            grip[c] *= self._air(c, others, ahead[c]) * (self._style.dare if self._chasing[c] or self._attacks[c] else 1.0)
        if self._battery:
            expert.most_accel = np.minimum(expert.most_accel, self._washed_wide())
        self.boost.use(self._chasing & ~self._battery.filling if self._battery else self._chasing)
        if self._battery:
            self._battery.update(self._chasing)
        self._joining &= np.abs(expert.offset) > JOINED_M
        grip = np.where(self._joining, grip * JOINING_CARE, grip)
        expert.brakes = self._brakes()
        if expert.hands:   # brakes leave the front tyres little to turn with: a wheel turned for it throws the car wide once they let go
            expert.hands.front_most = np.where(sim.last_pedal < -BRAKES_HARD, TURNS_MOST, 1.0)
        moved = (expert.path != path) | self._rejoining()
        if moved.any():
            self._easing.start(moved, *expert.beside_path(), self.felt * sim.car.grip(v))
        steady = (v > STEADY_MPS) & (self.felt > STEADY_GRIP)  # the engine is the limit there, not the tyres
        expert.throttle = np.where(steady, 1.0, self._easing.throttle)
        expert.aside = self._easing.step(sim.dt)
        self._keep_on_road(v)
        levels = np.arange(len(self._levels))
        expert.level = np.interp(-grip, -np.array(self._levels), levels)
        act = expert.act()
        if self._battery and race.trouble.flat.any():
            act[self._runs_on(ahead)] = 0.0, -1.0
        return act

    def _runs_on(self, ahead: np.ndarray) -> np.ndarray:
        """Cars that lost a tyre on their way into a bend and cannot stop behind the car there any more: turning in they would hit it on its
        line, straight on all the tyres can brake. [me, other] `ahead`: m along the road."""
        sim, race, expert = self.race.sim, self.race, self.expert
        on = np.zeros(sim.n_cars, dtype=bool)
        for c in np.flatnonzero(race.trouble.flat & race.running & (sim.v > FLAT_TURNS)):
            p, v = expert.path[c], sim.v[c]
            metres = np.linspace(0.0, 1.0, 9) * v
            bend = self._bend_at(p, sim.s[c] + metres)
            left = np.maximum(v**2 - 2 * self.felt[c] * float(sim.car._at("stop", v)) * metres, 0.0)   # speed squared there, at best
            if (left * np.abs(bend)).max() < RUNS_ON * self.felt[c] * float(sim.car.grip(v)):
                continue
            gap, closing = self._front[c] - sim.car.length, v - sim.v
            on[c] = ((ahead[c] > 0) & (gap > -sim.car.length) & (gap < RUNS_ON_S * closing) & ~race.absent).any()
        return on

    def _seen(self) -> tuple[np.ndarray, np.ndarray]:
        """[me, other]: m in front and m to the left as the driver sees it, in the direction that the two cars drive in on average. The
        metres along the middle of the road deceive in a hairpin: two cars nose to tail on its inside are 10 m apart there, or side by side."""
        sim = self.race.sim
        x, y = sim.x[None, :] - sim.x[:, None], sim.y[None, :] - sim.y[:, None]
        ex, ey = np.cos(sim.heading), np.sin(sim.heading)
        ex, ey = ex[None, :] + ex[:, None], ey[None, :] + ey[:, None]
        size = np.maximum(np.hypot(ex, ey), 0.1)
        return (x * ex + y * ey) / size, (y * ex - x * ey) / size

    def _bend_at(self, path: int, s):
        """1/m, + to the left: the bend of a path at `s` m along the road."""
        return np.interp(s % self.paths.length, *self._bends[path])

    def _washed_wide(self) -> np.ndarray:
        """Highest acceleration of cars whose front tyres slide and that run wide of their path for it: only a lower speed brings them back.
        On the throttle, as the plan has it there, the tyres stay past their best, heat up, and the car leaves the road."""
        sim, expert = self.race.sim, self.expert
        ahead = sim.s + WIDE_SEEN_S * np.maximum(sim.v, 0.0)
        off = sim.lateral - self.paths.lateral(expert.path, sim.s) - expert.aside[0]
        turns = np.array([self._bend_at(p, a) for a, p in zip(ahead, expert.path)])
        wide = -np.sign(turns) * off
        slides = (np.abs(sim.force[:, FORCE["slip_front"]]) > PAST_BEST) & (np.abs(turns) > STRAIGHT_BEND) & (wide > WIDE_M)
        return np.where(slides, -np.minimum(WIDE_LIFTS * (wide - WIDE_M), WIDE_MOST), np.inf)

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
        if self.race.pits is None:
            return np.zeros(self.race.sim.n_cars, dtype=bool)
        left = self._in_lane & ~self.race.pits.inside
        if not self.expert.releases_brakes and left.any():  # those drivers stay as they were, but where that would lead off the road
            left = left & self._swept_out()
        self._in_lane = self.race.pits.inside.copy()
        self._joining = (self._joining | left) & ~self._in_lane
        return left

    def _swept_out(self) -> np.ndarray:
        """Cars whose path leads away to an edge faster than they come back to it, so that they would cross the edge."""
        sim, path, beside = self.race.sim, self.expert.path, self.expert.beside_path()[0]
        track, out = sim.tracks[0], np.zeros(sim.n_cars, dtype=bool)
        for ahead in np.arange(10.0, SWEPT_LOOK_M, 10.0):
            s = (sim.s + ahead) % self.paths.length
            right, left = (np.interp(s, track.s, w, period=track.length) for w in (track.w_right, track.w_left))
            place = self.paths.lateral(path, s) + np.sign(beside) * np.maximum(np.abs(beside) - RETURNS * ahead, 0.0)
            out |= (place > left) | (place < -right)
        return out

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
            soon_low, soon_high = self._soon(v)
            low, high = np.maximum(low, np.minimum(soon_low, 0.0)), np.minimum(high, np.maximum(soon_high, 0.0))
            # Beside a soft verge that drift takes a wheel off the road, and the car spins (Melbourne, s 1040): aim that much further in.
            brakes, steady = sim.last_pedal < -DRIFTS_FROM, low < high - DRIFTS_M
            high = np.where(brakes & steady & (left > 0), np.minimum(high, np.maximum(sim.left - left - path - DRIFTS_M, low)), high)
            low = np.where(brakes & steady & (right > 0), np.maximum(low, np.minimum(right - sim.right - path + DRIFTS_M, high)), low)
            outside = np.maximum(sim.lateral - sim.left, -sim.lateral - sim.right) > OUTSIDE_M   # comes back by `Easing` alone
            wanted = np.where(outside, expert.aside[0], np.clip(expert.aside[0] + beside(self, low, high), low, high))
            self._held.forget(sim.held)
            expert.aside[:2] += self._held.step(expert.aside[0], wanted, wanted, sim.dt)
            return
        expert.aside[0] = np.clip(expert.aside[0], np.minimum(EDGE_ROOM_M - sim.right - path, shift),
                                  np.maximum(sim.left - EDGE_ROOM_M - path, shift))

    def _soon(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The narrowest (least, most) m beside its path that each car finds within EDGE_SEEN_S: where a path crosses the road to
        an apex, the edge comes nearer faster than a car beside it may be moved (a car that rejoins from the pits)."""
        n, expert = self._bounds.shape[2], self.expert
        first = (self.race.sim.s / STEP_M).astype(int)
        places = (first[:, None] + np.linspace(0, EDGE_SEEN_S, EDGE_LOOKS)[None] * v[:, None] / STEP_M).astype(int) % n
        low, high = self._bounds[:, expert.path[:, None], places]
        return low.max(axis=1), high.min(axis=1)

    def _shifts(self) -> np.ndarray:
        """(3, paths, stations every STEP_M): `keep_on_road` for each path."""
        sim = self.race.sim
        track, kerb = sim.tracks[0], sim.roads[0].kerb
        at = np.arange(0.0, track.length, STEP_M)
        left, right = (np.interp(at, track.s, w, period=track.length) for w in (track.w_left, track.w_right))
        near = np.round(at / track.length * len(track.s)).astype(int) % len(track.s)
        places = [self.paths.lateral(path, at) for path in (LINE, LEFT, RIGHT)]
        kept = None if self._kept is None else [k[near] for k in self._kept]
        if kept is not None:
            self._bounds = np.stack([np.stack([kept[1] - right - place, left - kept[0] - place]) for place in places], axis=1)
        return np.stack([keep_on_road(place, left, right, kerb[near], STEP_M, kept) for place in places], axis=1)

    def _windy(self) -> np.ndarray | float:
        """Share of the grip each car may count on over the next corner, with the wind there."""
        if self._sky is None or self._airflow is None:
            return 1.0
        if self._sky.weather is not self._wind:
            sim, plan = self.race.sim, self.expert.plans[LINE]
            at, speeds = plan.line.station_s, self.expert._speeds[0][LINE, :len(plan.line.station_s)]
            order = np.argsort(at) if self.expert.hands else slice(None)   # a line may begin just before the finish line
            speeds = np.interp(sim.tracks[0].s, at[order], speeds[order])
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
        if self._closing is not None and v < COASTS_FROM * plan.speed[here]:   # held up before: it would roll to a stop on the road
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

    def _follow(self, c: int, others: np.ndarray, ahead: np.ndarray) -> float:
        """Highest acceleration that keeps a safe gap to every car in this car's way."""
        sim, path = self.race.sim, self.expert.path[c]
        near = (self._style.chase_s if self._chasing[c] else self._style.follow_s) + FIRST_LAP_S * self._first_lap[c]
        v, brakes = sim.v[c], SURE_BRAKES * float(sim.car._at("stop", max(sim.v[c], 1.0)))
        most = np.inf
        for o in others:
            away = ahead[o]
            now = abs(sim.lateral[o] - sim.lateral[c]) < IN_WAY_M
            if self._battery is not None and 0 < ahead[o] < SEEN_M:
                away = min(away, float(np.hypot(self._front[c, o], self._side_by[c, o])))
                now = now or abs(self._side_by[c, o]) < IN_WAY_M and self._front[c, o] > 0
            later = abs(sim.lateral[o] - self.paths.lateral(path, sim.s[o])) < IN_WAY_M or self._meet(c, o)
            gap = away - sim.car.length - GAP_M
            later = later or self._closing is not None and self._closing.meets(c, o, gap)
            if self._battery is not None and ahead[o] > YIELDS_M and not self._stranded[o]:
                if gap < 0 and not now and self._joins(c, o, YIELD_S):   # half a car behind and nowhere to go: the one behind lifts
                    most = min(most, KEEP_SPEED * (sim.v[o] - YIELD_MPS - v))
                later = later or path == LINE and gap >= 0 and not self._lets_by(o) and self._joins(c, o, JOIN_S)
            if ahead[o] <= 0 or not now and (gap < 0 or not later):
                continue
            if self._stranded[o]:
                gap -= STOP_SHORT_M - GAP_M
                if not later and v < CREEP:  # steering round it
                    most = min(most, KEEP_SPEED * (CREEP - v))
                    continue
            closing, its = v - sim.v[o], sim.force[o, FORCE["ax"]]
            alone = self._battery is not None and not self._first_lap[c] and not self._queues(o)
            metres = ((DUEL_M if alone else FOLLOW_M) + sim.car.length) * ahead[o] / max(away, 1.0) - sim.car.length if away < ahead[o] else DUEL_M if alone else FOLLOW_M
            kept = None if self._stranded[o] else follow(self._trail, self.race.t, o, sim.s[c], v, sim.car.length,
                                                         min(near, DUEL_S) if alone else near, metres)
            if alone and kept is not None and self._chasing[c] and path == LINE and self._straight(c):   # a run in the slipstream
                kept = max(kept, its + KEEP_SPEED * (np.sqrt(2 * RUN_BRAKES * max(gap + GAP_M - RUN_UP_M, 0.0)) - closing))
            by_distance = its + KEEP_GAP * (gap - GAP_S * v) - KEEP_SPEED * closing
            if kept is None:
                kept = by_distance
            elif gap < TIGHT_M:
                kept = min(kept, by_distance)
            elif closing < self._style.closing:  # it is getting away, as at the start: no need to be as slow as it was here
                kept = max(kept, by_distance)
            most = min(most, kept)
            if self._room is not None and not self._stranded[o]:  # room to brake behind it for the next corner
                most = min(most, self._room.most(c, o, gap, self.felt, (DRIVES_ON if alone else 0.0) if self._battery else None))
            if self._battery is not None and closing > 0 and gap < SEEN_M:   # in a bend: what the tyres still give, and the car ahead slows too
                turning = self._room.left_by_turning(c, self.felt[c])
                needs = closing**2 / (2 * max(gap, 0.5)) - min(its, 0.0)
                if turning < IN_BEND and needs > OWN_BRAKES * self.felt[c] * turning * brakes / SURE_BRAKES:
                    most = min(most, -needs)
            if closing > 0 and closing**2 > brakes * gap:  # brake now, or it will take more than half the brakes
                most = min(most, min(its, 0.0) - closing**2 / (2 * max(gap, 0.5)))
        return most

    def _joins(self, c: int, o: int, seconds: float) -> bool:
        """Whether the ways of two cars on different paths come together within so many seconds."""
        sim, path = self.race.sim, self.expert.path
        if path[c] == path[o]:     # one of them still comes over to it from the pits
            return bool(self._joining[c] or self._joining[o])
        places, beside = sim.s[o] + np.linspace(0.2, seconds, 6) * max(sim.v[o], 5.0), self.expert.aside[0]
        apart = self.paths.lateral(path[o], places) - self.paths.lateral(path[c], places)
        return bool((np.abs(apart + (beside[o] - beside[c] if seconds == YIELD_S else 0.0)) < IN_WAY_M).any())

    def _lets_by(self, o: int) -> bool:
        """Whether car o has left the line for a faster one: it stays there until that one is past, so its way back does not count."""
        return False

    def _queues(self, o: int) -> bool:
        """Whether car o has another one close in front: it may then be much slower in a corner than its plan, and those behind it leave more room."""
        sim, race = self.race.sim, self.race
        ahead = (sim.s - sim.s[o]) % self.paths.length
        ahead[o] = np.inf
        return bool(((ahead < QUEUE_S * max(sim.v[o], 10.0)) & ~race.absent).any())

    def _air(self, c: int, others: np.ndarray, ahead: np.ndarray) -> float:
        """Share of grip left behind the nearest car ahead, judged at the distance there will be in the next corner."""
        sim, expert = self.race.sim, self.expert
        front = [ahead[o] for o in others if ahead[o] > sim.car.length]
        if not front:
            return 1.0
        here, planned = bisect_left(expert.stations[LINE], sim.s[c]), expert._speeds[0][LINE]
        steps = int(2.0 * max(sim.v[c], 0.0) / expert._gap[LINE]) + 1
        slow = slowest(planned, planned, 0.0, here, steps, expert._n[LINE])
        gap, beside = max(min(front) * min(slow / max(sim.v[c], 1.0), 1.0), sim.car.length), 0.0
        if self._battery is not None:   # what counts there is the time between the two: under braking the distance has shrunk before the car itself is slow
            nearest = min((o for o in others if ahead[o] > sim.car.length), key=lambda o: ahead[o])
            behind = self.race.t - self._trail.at(nearest, sim.s[c])[0]
            gap = max(gap, behind * slow) if 0 < behind < SEE_S else gap
            beside = self._out_of_wake(c, nearest) / (WAKE_HALF_WIDTH_M + WAKE_SPREAD * gap)
        start, rate = self._dirty
        lost = start * np.exp(-rate * gap - 0.5 * beside**2)
        lift = 0.5 * 1.2 * sim.car.lift_area * slow**2
        return 1.0 - lost * lift / (lift + 9.81 * sim.car.mass)

    def _out_of_wake(self, c: int, o: int) -> float:
        """m sideways between car c and the wake of car o, now and on their paths over the next second: the least of it. On the other half of
        the road the air is clean, and a driver who does not count on that brakes far too early beside the car that he attacks."""
        sim, path = self.race.sim, self.expert.path
        apart = abs(sim.lateral[c] - sim.lateral[o])
        if path[c] == path[o] or apart < 1.0:
            return 0.0
        places = sim.s[c] + np.linspace(0.0, 1.0, 5) * max(sim.v[c], 1.0)
        return float(min(apart, np.abs(self.paths.lateral(path[c], places) - self.paths.lateral(path[o], places)).min()))
