"""Drivers for a race: the expert, plus what it takes to drive among others.

Each driver picks one of three paths (racing line, left half, right half), the share of grip it can count on
in the air behind another car, and the most it may accelerate without running into the car ahead.
Rules, not learning. They go round a wreck, spare a damaged car, and park one that has broken down beside the line.
"""
from __future__ import annotations

import numpy as np

from f1sim.sim.dynamics import FORCE
from f1sim.sim.expert import ExpertDriver
from f1sim.sim.weather import Sky

from .easing import Easing
from .paths import GRIP_LEVELS, LEFT, LINE, RIGHT, WET_LEVELS, paths_for
from .race import Race
from .saving import Saving, metres_to_braking
from .wake import _decay

OVERLAP_M, NEARLY_M = 6.0, 11.0        # along the road: beside, and beside if it is also on other ground
CALM_BEND, CALM_BRAKE = 0.5, 8.0       # share of grip in a bend and m/s^2 of braking up to which a path is changed
IN_WAY_M = 2.3             # closer sideways than this, a car ahead blocks the way
PASS_WITHIN_M = 35.0       # go for a pass when this near...
CLOSING = 1.0              # ...and this much faster (m/s), or stuck behind a slower driver
FASTER = 0.015             # share of grip by which a driver must be better to try without closing yet
STRAIGHT, STRAIGHT_S = 0.004, 1.0      # 1/m: a pass starts only if the road bends less for this long
SEE_S = 3.0
GAP_M, GAP_S = 2.0, 0.15   # nose to tail when following
KEEP_GAP, KEEP_SPEED = 1.5, 2.5        # 1/s^2 and 1/s: how firmly gap and speed difference are corrected
SURE_BRAKES = 0.6          # share of full braking a driver counts on behind another car
WET_JUDGED_AT = 60.0       # m/s: the speed for which a driver judges a wet road
HEAVY_JUDGED_AT = 60.0     # m/s: the same for a car heavy with fuel
TRUST_PER_S = 0.02         # grip a driver dares to add each second as the road improves
PIT_BRAKING = 15.0         # m/s^2: brake for the pit lane when this much is needed
STOP_SHORT_M = 14.0        # room to steer round a stranded car when stopping behind it
CREEP = 4.0                # m/s past it
PARK = -4.0                # m/s^2 for a car that has broken down
PACE_MEAN, PACE_SPREAD = 0.97, 0.015   # drivers' share of the expert's grip


class RaceDrivers:
    """Drives the whole field. `pace` is the share of the expert's grip each driver uses, by default mixed. `fast`: on the
    racing line of least lap time (track/fast_line.py)."""

    def __init__(self, race: Race, pace: np.ndarray | None = None, saving: Saving | None = None,
                 fast: bool = False):
        self.race = race
        n = race.sim.n_cars
        self._sky = next((e for e in race.sim.effects if isinstance(e, Sky)), None)
        self._levels = GRIP_LEVELS if self._sky is None and race.damage is None else WET_LEVELS
        self.paths = paths_for(race.sim.names[0], race.sim.car, self._levels, fast)
        self.felt = np.ones(n)  # share of the usual grip each driver counts on in this weather
        self.expert = ExpertDriver(race.sim, levels=self.paths.plans)
        drawn = np.random.default_rng(race.seed).normal(PACE_MEAN, PACE_SPREAD, n).clip(0.92, 1.0)
        self.pace = drawn if pace is None else np.asarray(pace, dtype=float)
        self._easing = Easing(n)
        middle = 0.5 * (race.sim.left - race.sim.right)
        self.expert.path[:] = np.where(race.sim.lateral > middle, LEFT, RIGHT)  # off the grid in two columns
        self.saving = saving
        self._to_braking = [metres_to_braking(p.accel, p.line.length / len(p.accel)) for p in self.expert.plans] if saving else []
        self._dirty = _decay(race.wake.downforce_loss_10m, race.wake.downforce_loss_20m)

    def act(self) -> np.ndarray:
        sim, expert, race = self.race.sim, self.expert, self.race
        length = self.paths.length
        ahead = (sim.s[None, :] - sim.s[:, None] + length / 2) % length - length / 2  # [me, other]
        there = ~race.absent
        self._stranded, self._parking = race.stranded, race.trouble.broken_down
        expert.trust[:] = self._feel()
        grip = self.pace * GRIP_LEVELS[0] * self.felt
        if self.saving:
            self.saving.update()
            grip = grip * self.saving.grip
        v = np.maximum(sim.v, 1.0)
        self._calm = ((np.abs(sim.force[:, FORCE["ay"]]) < CALM_BEND * self.felt * sim.car.grip(v))
                      & (sim.force[:, FORCE["ax"]] > -CALM_BRAKE - sim.car.drag_force(v) / sim.car.mass))
        path = expert.path.copy()
        for c in np.flatnonzero(race.running):
            others = np.flatnonzero(there & (np.abs(ahead[c]) < max(SEE_S * sim.v[c], 30.0)))
            others = others[others != c]
            expert.path[c] = self._choose(c, others, ahead[c])
            expert.most_accel[c] = min(self._follow(c, others, ahead[c]), self._pit_entry(c), self._lift(c),
                                       PARK if self._parking[c] else np.inf)
            grip[c] *= self._air(c, others, ahead[c])
        moved = expert.path != path
        if moved.any():
            self._easing.start(moved, *expert.beside_path(), self.felt * sim.car.grip(v))
        expert.throttle = self._easing.throttle
        expert.aside = self._easing.step(sim.dt)
        levels = np.arange(len(self._levels))
        expert.level = np.interp(-grip, -np.array(self._levels), levels)
        return expert.act()

    def _feel(self) -> np.ndarray:
        """Grip of road, tyres, a damaged car and one heavy with fuel as the driver judges it: a loss counts at once,
        confidence returns slowly."""
        sim = self.race.sim
        if self._sky is None and sim.condition is None and self.race.damage is None:
            return self.felt
        now = np.ones(sim.n_cars) if self._sky is None else self._sky.grip_at_speed(sim, WET_JUDGED_AT)
        if sim.condition is not None:
            out = sim.condition.outputs
            now = now * np.minimum(out.grip_front, out.grip_rear) * _heavy(sim)
        if self.race.damage is not None:
            now = now * self.race.trouble.grip()
        self.felt = np.minimum(np.minimum(now, 1.0), self.felt + TRUST_PER_S * sim.dt)
        return self.felt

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
        return wanted if self._calm[c] else self.expert.path[c]

    def _wanted(self, c: int, others: np.ndarray, ahead: np.ndarray) -> int:
        sim, path = self.race.sim, self.expert.path
        now = path[c]
        beside = [o for o in others if not self._stranded[o] and (abs(ahead[o]) < OVERLAP_M
                  or abs(ahead[o]) < NEARLY_M and abs(sim.lateral[o] - sim.lateral[c]) > IN_WAY_M)]
        if beside:
            left = sum(sim.lateral[o] > sim.lateral[c] for o in beside)
            return RIGHT if left == len(beside) else LEFT if left == 0 else now
        if self._parking[c]:
            return LEFT if sim.lateral[c] > 0.5 * (sim.left[c] - sim.right[c]) else RIGHT
        wrecks = [o for o in others if self._stranded[o] and ahead[o] > -OVERLAP_M]
        if wrecks:  # one after the other: there may be no path that is clear of all
            nearest = min(ahead[o] for o in wrecks)
            return self._round(now, [o for o in wrecks if ahead[o] < nearest + OVERLAP_M])
        front = [o for o in others if 0 < ahead[o] < PASS_WITHIN_M
                 and abs(sim.lateral[o] - self.paths.lateral(LINE, sim.s[o])) < IN_WAY_M]
        if not front:
            return LINE
        leader = min(front, key=lambda o: ahead[o])
        faster = sim.v[c] - sim.v[leader] > CLOSING or self.pace[c] - self.pace[leader] > FASTER or sim.v[leader] < 0.5 * sim.v[c]
        if not faster:
            return LINE
        if now != LINE:
            return now
        if not self._straight(c):
            return LINE
        middle = 0.5 * (sim.left[leader] - sim.right[leader])
        return RIGHT if sim.lateral[leader] > middle else LEFT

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
        v, brakes = sim.v[c], SURE_BRAKES * float(sim.car._at("stop", max(sim.v[c], 1.0)))
        most = np.inf
        for o in others:
            now = abs(sim.lateral[o] - sim.lateral[c]) < IN_WAY_M
            later = abs(sim.lateral[o] - self.paths.lateral(path, sim.s[o])) < IN_WAY_M
            gap = ahead[o] - sim.car.length - GAP_M
            if ahead[o] <= 0 or not now and (gap < 0 or not later):
                continue
            if self._stranded[o]:
                gap -= STOP_SHORT_M - GAP_M
                if not later and v < CREEP:  # steering round it
                    most = min(most, KEEP_SPEED * (CREEP - v))
                    continue
            closing, its = v - sim.v[o], sim.force[o, FORCE["ax"]]
            most = min(most, its + KEEP_GAP * (gap - GAP_S * v) - KEEP_SPEED * closing)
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


def _heavy(sim) -> np.ndarray:
    """Cornering grip left with the fuel on board: weight loads the tyres as much as it has to be turned, but the
    downforce has to turn more mass."""
    down = 0.5 * 1.2 * sim.car.lift_area * HEAVY_JUDGED_AT**2
    return (9.81 + down / sim.mass) / (9.81 + down / sim.car.mass)
