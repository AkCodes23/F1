"""A race: a field of cars on one circuit that affect each other.

Joins the simulator with the grid, slipstream, contact, the one-second DRS rule and the race order. The cars
themselves stay in `sim` (BatchSim); this class only changes their surroundings and what contact does to them.

Who is out: a car that was hit hard, stands still for long with a free road, is far off the road, or has broken down
(with the effect Damage) and come to rest. It stays an obstacle until the marshals clear it, and then is no longer there
for the others.
"""
from __future__ import annotations

import numpy as np

from f1sim.sim.batch import BatchSim
from f1sim.sim.damage import struck_side
from f1sim.sim.dynamics import COND
from f1sim.sim.runoff import into_barriers
from f1sim.sim.weather import Sky

from .contact import resolve_contacts
from .grid import CARS, starting_grid
from .pitstops import PitStops
from .order import DetectionLines, RaceOrder, count_overtakes, race_order
from .realism import NOTHING
from .trouble import Trouble
from .wake import ERAS, axles, wake_effect

HARD_HIT = 14.0            # m/s closing speed that breaks the car (ESTIMATE)
STANDING_MPS, STANDING_S = 2.0, 8.0    # slower than this for this long: stuck
BLOCKED_M = 15.0           # a car this near in front of a standing one is why it stands
STRANDED_S = 1.0           # standing this long for no such reason: the others drive round it
FAR_OFF_M = 12.0           # this far beyond the white line the car is in the barriers or gravel (ESTIMATE)
CLEARED_AFTER_S = 10.0     # ESTIMATE; a real race would use yellow flags or a safety car
DETECTION_BEFORE_M = 150.0 # ESTIMATE: from the detection line to the zone, where drs_lines.py has no real place
LEAST_DRIFT_SPEED = 20.0   # m/s: a wake is not followed for longer than a car at this speed needs [E]
DRS_FROM_LAP = 1           # completed laps before DRS is allowed


class Race:
    """`order`, `out`, `hits` and `passes` describe the race so far; index is the car, car 0 started on pole."""

    def __init__(self, track: str, cars: int = CARS, laps: int = 5, car: str = "f1-2025", wearing: bool = False,
                 era: str = "2025", seed: int = 0, pits: bool = False, fuel: float | None = None, order=None, effects=(),
                 stint_model=None):
        """`pits`: cars stop for tyres (needs wearing). `fuel`: kg at the start. `order`: car on each grid slot, None for
        an empty one, for example StartingGrid.slots of a Weekend. `stint_model`: what the pit wall expects of the tyres,
        a function of the seconds of a dry lap that gives a strategy.StintModel."""
        self.sim = sim = BatchSim([track], cars, car, wearing=wearing, effects=effects)
        if not sim.car.dynamic:
            raise ValueError("a race needs the realistic car")
        sim.free_drive = True  # going wide costs time, it does not stop the car
        self.laps, self.seed, self.wake = laps, seed, ERAS[era]
        self.wake_tow = None  # the long tow, race/wake.py `TOW`: likewise
        self.wake_shift = 0.0  # dirty air takes more from the front: race/wake.py `axles`; full_race sets it for the corrected car
        self.wake_wind: Sky | None = None   # its crosswind carries the wakes away; likewise
        self.realism, self.starts = NOTHING, None  # human and race-day features (realism.py), off
        self.trouble = Trouble(sim)
        self.damage = self.trouble.damage
        self._race = np.zeros(cars, dtype=np.int64)
        self._lap = np.full(cars, sim.tracks[0].length)
        self.zones = _zones(sim.roads[0].drs, sim.tracks[0])
        self.detect_at([(start - DETECTION_BEFORE_M) % self._lap[0] for start, _ in self.zones])
        self.eligible = self._lines.eligible.copy()
        self.t = 0.0
        self.out, self.cleared = np.zeros(cars, dtype=bool), np.zeros(cars, dtype=bool)
        self.hits, self.passes = np.zeros(cars, dtype=np.int64), np.zeros(cars, dtype=np.int64)
        self.finish_time = np.full(cars, np.nan)
        self._standing, self._out_for = np.zeros(cars), np.zeros(cars)
        self._moved = np.zeros(cars, dtype=bool)
        self.flag_laps = np.zeros(cars, dtype=np.int64)
        self.best_lap = np.full(cars, np.nan)
        self.pits = PitStops(self) if pits else None
        if self.pits and stint_model:
            self.pits.model = stint_model(self.pits.model.base)
        slots = list(range(cars)) if order is None else list(order)
        if sorted(c for c in slots if c is not None) != list(range(cars)) or len(slots) > CARS:
            raise ValueError("the grid order must name every car once")
        self.grid = starting_grid(sim.tracks[0], len(slots))
        self._fit(fuel)
        for slot, c in enumerate(slots):
            if c is not None:
                self.place(c, self.grid.distance[slot], self.grid.lateral[slot])

    @property
    def distance(self) -> np.ndarray:
        """Metres since the finish line at the start of lap 1."""
        return self.sim.start + self.sim.travelled

    @property
    def absent(self) -> np.ndarray:
        """Cars that the others cannot meet: cleared away, or in the pit lane."""
        return self.cleared | self.sim.held

    @property
    def stranded(self) -> np.ndarray:
        """Cars on the circuit that will not move out of the way by themselves."""
        return ~self.absent & (self.out | (self._standing > STRANDED_S))

    def _fit(self, fuel: float | None) -> None:
        tyres = self.pits.choose_start_tyres(self.laps) if self.pits else None
        for c in range(self.sim.n_cars):
            setup = ({} if fuel is None else {"fuel": fuel}) | ({} if tyres is None else {"compound": tyres[c]})
            if setup:
                self.sim.fit(c, **setup)

    @property
    def running(self) -> np.ndarray:
        return ~self.out

    @property
    def finished(self) -> bool:
        return bool((self.out | ~np.isnan(self.finish_time)).all())

    def place(self, c: int, distance: float, lateral: float = 0.0, speed: float = 0.0) -> None:
        self.sim.place(c, distance, lateral, speed)
        self.sim.start[c] = distance
        self.sim.laps[c] = max(0, int(distance // self._lap[c]))
        self.order = self._order()

    def recover(self, c: int) -> None:
        """Put a car that went off back on the middle of the road, standing, where it left. For a car that a person drives."""
        sim = self.sim
        sim.carry(c, *sim.tracks[0].pose_at(sim.s[c], 0.0), 0.0)
        self.out[c] = self.cleared[c] = self._moved[c] = False
        self._standing[c] = self._out_for[c] = 0.0

    def _order(self) -> RaceOrder:
        return race_order(self.distance, self.sim.v, self._race, self.running, self._lap)

    def step(self, actions: np.ndarray) -> None:
        """Apply [steer, pedal] per car. Cars that are out brake, whatever is asked."""
        sim = self.sim
        self._surround()
        if self.pits:
            self.pits.before_step()
        actions = np.where(self.out[:, None], [0.0, -1.0], actions)
        before, in_lane = self.distance, sim.held.copy()
        sim.step(actions)
        if self.pits:
            self.pits.after_step(before)
        self._touch()
        after = self.distance
        if sim.wearing:  # crossing the line from the grid is not a lap on the tyres
            sim.condition.state.tyre_laps[(before < 0) & (after >= 0)] = 0.0
        self.eligible = self._lines.update(before, after, np.full(sim.n_cars, self.t), sim.dt, self._race, self.running)
        self._take_flag(before, after)
        self.t += sim.dt
        self._retire()
        old, self.order = self.order.position, self._order()
        on_road = ~(in_lane | sim.held)  # places that change through a pit stop are not won by overtaking
        self.passes += count_overtakes(np.where(on_road, old, 0), self.order.position, self._race)[0]

    def _surround(self) -> None:
        """Slipstream, dirty air and DRS permission for the coming step."""
        sim = self.sim
        drag, down = wake_effect(sim.s, sim.lateral, self._race, ~self.absent, self._lap, self.wake, self._wake_drift(), self.wake_tow)
        sim.cond[:, COND["drag"]] = drag
        if self.wake_shift:
            sim.cond[:, COND["lift_front"]], sim.cond[:, COND["lift_rear"]] = axles(down, sim.car.aero_front, self.wake_shift)
        else:
            sim.cond[:, COND["lift_front"]] = sim.cond[:, COND["lift_rear"]] = down
        allowed = np.zeros(sim.n_cars, dtype=bool)
        for i, (start, end) in enumerate(self.zones):
            inside = (sim.s - start) % self._lap < (end - start) % self._lap
            allowed |= inside & self.eligible[:, i]
        sim.drs_allowed[:] = allowed | getattr(sim.car, "straight_mode", False)  # in 2026 the wings open for everybody

    def _wake_drift(self) -> np.ndarray | None:
        """m to the left that a wake moves for every metre behind its car. The wind is that of the last step."""
        if self.wake_wind is None:
            return None
        return self.wake_wind.crosswind / np.maximum(self.sim.v, LEAST_DRIFT_SPEED)

    def _touch(self) -> None:
        sim, car, n = self.sim, self.sim.car, self.sim.n_cars
        new = resolve_contacts(sim.x, sim.y, sim.heading, sim.v, sim.vy, sim.yaw_rate, sim.mass,
                               np.full(n, car.yaw_inertia), np.full(n, car.length), np.full(n, car.width),
                               self._race, ~self.absent, sim.s, self._lap, sim.dt)
        hit = new.severity > 0
        crash = None if self.damage is None else self.damage.crash
        if crash is not None and hit.any():
            self.damage.struck(sim, np.flatnonzero(hit), new.touch[hit])
        elif self.damage is not None and hit.any():  # who was slowed down ran into the other with its nose
            cars = np.flatnonzero(hit)
            front = new.vx[cars] < sim.v[cars]
            side = struck_side(*([a[cars] for a in state] for state in ((sim.v, sim.vy, sim.yaw_rate), new[2:5])), front,
                               sim.mass[cars], car.yaw_inertia, car.length / 2, car.width / 2)
            self.damage.hit(cars, new.severity[cars], front, side)
        for c in np.flatnonzero(hit):
            sim.x[c], sim.y[c], sim.v[c], sim.vy[c], sim.yaw_rate[c] = (a[c] for a in new[:5])
            sim.relocate(c)
        self.hits += hit
        self._throw_out(new.severity > HARD_HIT if crash is None else new.touch[:, 0] > crash.wreck)

    def _take_flag(self, before, after) -> None:
        """The leader ends the race; everyone else finishes at their own next crossing of the line."""
        goal = self.laps * self._lap
        if not np.isnan(self.finish_time).all():
            goal = np.minimum(goal, np.ceil(np.maximum(before, 1e-9) / self._lap) * self._lap)
        crossed = np.isnan(self.finish_time) & self.running & (before < goal) & (after >= goal)
        share = (goal - before)[crossed] / (after - before)[crossed]
        self.finish_time[crossed] = self.t + self.sim.dt * share
        self.flag_laps[crossed] = np.round(np.broadcast_to(goal, after.shape)[crossed] / self._lap[crossed])
        racing = crossed | np.isnan(self.finish_time)
        self.best_lap[racing] = np.fmin(self.best_lap, self.sim.last_lap)[racing]

    def _retire(self) -> None:
        sim = self.sim
        self._moved |= sim.v > STANDING_MPS
        stuck = self._moved & ~sim.held & (np.abs(sim.v) < STANDING_MPS)
        self._throw_out(stuck & self.trouble.broken_down)
        if stuck.any():
            stuck &= ~self._blocked()
        self._standing = np.where(stuck, self._standing + sim.dt, 0.0)
        self._throw_out((self._standing > STANDING_S) | into_barriers(sim, FAR_OFF_M))
        self._out_for += sim.dt * self.out
        self.cleared |= self._out_for > CLEARED_AFTER_S

    def _blocked(self) -> np.ndarray:
        """Cars with another one close in front. The first of a queue is not blocked, so it cannot wait for ever."""
        ahead = (self.sim.s[None, :] - self.sim.s[:, None]) % self._lap[0]
        return ((ahead > 0) & (ahead < BLOCKED_M) & ~self.absent).any(axis=1)

    def _throw_out(self, cars: np.ndarray) -> None:
        self.out |= cars & np.isnan(self.finish_time)

    def result(self) -> list[int]:
        """Cars in race order: finishers by laps and time, then the rest by distance."""
        done = ~np.isnan(self.finish_time)
        return sorted(range(self.sim.n_cars), key=lambda c: (False, -self.flag_laps[c], self.finish_time[c]) if done[c]
                      else (True, -self.distance[c], 0))

    @property
    def laps_done(self) -> np.ndarray:
        """Laps completed at the flag, or so far. Driving on after the flag does not count."""
        return np.where(np.isnan(self.finish_time), np.maximum(self.distance // self._lap, 0), self.flag_laps).astype(int)

    def detect_at(self, places) -> None:
        """Before the race: where the gaps are measured that open DRS, in m from the start line, one place for each zone."""
        self.detection = np.array(places, dtype=float)
        if len(self.detection) != len(self.zones):
            raise ValueError(f"{len(self.zones)} zones need as many detection lines, not {len(self.detection)}")
        self._lines = DetectionLines(np.tile(self.detection, (self.sim.n_cars, 1)), self._lap, min_laps=DRS_FROM_LAP)

    @property
    def fastest_lap(self) -> int | None:
        """The car with the fastest lap, None before anyone has completed one."""
        return None if np.isnan(self.best_lap).all() else int(np.nanargmin(self.best_lap))


def _zones(inside: np.ndarray, track) -> list[tuple[float, float]]:
    """(start, end) arc length of each DRS zone; the end is smaller for a zone over the finish line."""
    starts = np.flatnonzero(inside & ~np.roll(inside, 1))
    ends = np.flatnonzero(~inside & np.roll(inside, 1))
    if len(starts) and ends[0] < starts[0]:
        ends = np.roll(ends, -1)
    return [(float(track.s[a]), float(track.s[b])) for a, b in zip(starts, ends)]
