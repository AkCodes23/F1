"""Many independent cars in one process, each on its own circuit. Cars do not interact."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from f1sim.car.params import CARS, CarParams, speed_profile
from f1sim.car.dynamic import GRAVITY, DynamicCar
from f1sim.track.progress import ON_LINE_M
from f1sim.track.road import GRASS_GRIP, KERB_GRIP, KERB_WIDTH_M, Road, flattened, load_road

from . import dynamics, kernel
from .wearing import Wearing

CONTROL_HZ = 20
SUBSTEPS = 2
RAY_ANGLES = np.radians([-90, -45, -20, -8, 0, 8, 20, 45, 90])  # right to left
RAY_RANGE_M = 200.0
RAY_BACK, RAY_AHEAD = 10, 105  # stations (about 2 m each) searched for edges
LOOK_AHEAD_M = np.array([0, 10, 20, 35, 50, 70, 90, 120, 150, 200, 250, 300], dtype=float)
OBS_SIZE = 8 + len(RAY_ANGLES) + len(LOOK_AHEAD_M) - 1
SLOPE_AHEAD_M, CREST_AHEAD_M = (0, 60, 150), (40, 100, 180)  # hills the driver of a dynamic car sees coming
DYNAMIC_OBS = 8 + len(SLOPE_AHEAD_M) + len(CREST_AHEAD_M)  # see _sense_motion and _sense_road


def observation_size(car: CarParams | DynamicCar | str) -> int:
    return OBS_SIZE + DYNAMIC_OBS * (CARS[car] if isinstance(car, str) else car).dynamic


@lru_cache(maxsize=None)
def cached_profile(name: str, car: CarParams | DynamicCar) -> np.ndarray:
    road = load_road(name, car)
    return speed_profile(road.track, car, hills=road if car.dynamic else None)[0]


class BatchSim:
    """State lives in flat arrays indexed by car: x, y, heading, v, s, lateral, off, laps, last_lap...

    `laps` counts line-to-line laps as LapProgress does. `last_lap` is that lap's time in seconds,
    interpolated to the moment the line was crossed.

    With a dynamic car, `v` is the speed along the car and these are used as well: vy (sideways, + left),
    yaw_rate, gear, rpm, drs, `force` (columns: dynamics.FORCE) and two inputs the caller may set:
    `drs_allowed` (DRS also needs a zone) and `cond` (columns: dynamics.COND), which holds wear, slipstream
    and so on. The simulator itself fills in slope, bank and heave, and lowers the grip on kerbs and grass.

    `wearing=True` (dynamic car only) also simulates tyre heat and wear, brake heat, fuel and ERS; `fit` sets
    what a car starts with. Otherwise `condition` is None and every lap is driven on a fresh qualifying car.

    `effects` (dynamic car only) adds optional physics such as ride height or weather, see sim/effects.py.

    `off`: the simple car's centre is over the white line; the dynamic car has all four wheels over it.
    """

    def __init__(self, tracks: list[str], n_cars: int, car: CarParams | DynamicCar | str = "f1", plain: bool = False,
                 wearing: bool = False, effects=()):
        self.car = CARS[car] if isinstance(car, str) else car
        if wearing and not self.car.dynamic:
            raise ValueError("only a dynamic car can wear")
        if effects and not self.car.dynamic:
            raise ValueError("only a dynamic car can have effects")
        self.effects = ()  # none while the state below is being made
        self.runoff = None  # what lies beside the road, if sim/runoff.py is among the effects
        self.wearing = Wearing(n_cars, self.car) if wearing else None
        self.names = list(tracks)
        self.roads = [load_road(name, self.car) for name in self.names]
        self.plain = plain  # flat asphalt everywhere, to study the car alone
        if plain:
            self.roads = [flattened(road) for road in self.roads]
        self.tracks = [road.track for road in self.roads]
        self.limit_beyond = self.car.width / 2 if self.car.dynamic else 0.0  # m past the line before it is "off"
        self.n_cars, self.dt = n_cars, 1.0 / CONTROL_HZ
        self.free_drive = False  # True: keep simulating cars that are off the track
        self.held = np.zeros(n_cars, dtype=bool)  # cars that something else moves with `carry`, such as the pit lane
        self._p = self.car.array()
        self.obs_size = observation_size(self.car)
        self._pack()
        self.track_id = np.arange(n_cars) % len(self.tracks)
        for name in ("x", "y", "heading", "v", "steer", "load", "s", "lateral", "right", "left",
                     "travelled", "start", "t", "last_steer", "last_pedal", "_crossed", "vy", "yaw_rate", "rpm", "_limits"):
            setattr(self, name, np.zeros(n_cars))
        self.last_lap = np.full(n_cars, np.nan)
        self.laps = np.zeros(n_cars, dtype=np.int64)
        self.near = np.zeros(n_cars, dtype=np.int64)
        self.off = np.zeros(n_cars, dtype=bool)
        self.spawns = np.zeros(n_cars, dtype=np.int64)  # how often each car has been placed
        self.gear = np.ones(n_cars, dtype=np.int64)
        self.drs, self.drs_allowed = np.zeros(n_cars, dtype=bool), np.ones(n_cars, dtype=bool)
        self.force = np.zeros((n_cars, len(dynamics.FORCE)))
        self.cond = np.tile(dynamics.NEUTRAL, (n_cars, 1))
        self.surface = np.ones(n_cars)  # share of the asphalt's grip under the wheels
        if self.car.dynamic:
            self._gears, self._grip_table = self.car.gears(), self.car.grip_table
        self._rays = np.zeros((n_cars, len(RAY_ANGLES)))
        self.effects = tuple(effects)
        for effect in self.effects:
            effect.bind(self)
        for c in range(n_cars):
            self.place(c, s=0.0)

    @property
    def condition(self):
        return self.wearing and self.wearing.condition

    def fit(self, c: int, **setup) -> None:
        """Fuel (kg), compound, tyre_temp, brake_temp and charge (J) that car c has at every `place`."""
        if self.wearing is None:
            raise ValueError("this simulation was made without wearing=True")
        self.wearing.fit(c, **setup)

    @property
    def mass(self) -> np.ndarray:
        """kg of each car now."""
        extra = self.cond[:, dynamics.COND["extra_mass"]]
        return self.car.mass + extra + (self.wearing.extra_mass if self.wearing else 0.0)

    def _pack(self) -> None:
        """Pad every circuit to the same number of stations so the kernel can index by circuit."""
        size = max(len(t.s) for t in self.tracks)

        def padded(columns):
            out = np.zeros((len(columns), size))
            for row, column in zip(out, columns):
                row[: len(column)] = column
            return out

        ts = self.tracks
        self._n = np.array([len(t.s) for t in ts])
        self._length = np.array([t.length for t in ts])
        self._cx, self._cy = padded([t.centre[:, 0] for t in ts]), padded([t.centre[:, 1] for t in ts])
        self._ss = padded([t.s for t in ts])
        self._wr, self._wl = padded([t.w_right for t in ts]), padded([t.w_left for t in ts])
        self._ex = np.stack([padded([t.left[:, 0] for t in ts]), padded([t.right[:, 0] for t in ts])], axis=1)
        self._ey = np.stack([padded([t.left[:, 1] for t in ts]), padded([t.right[:, 1] for t in ts])], axis=1)
        raw = [np.arctan2(t.tangent[:, 1], t.tangent[:, 0]) for t in ts]
        self._theta = padded([np.unwrap(a) for a in raw])
        self._slope, self._crest = padded([r.slope for r in self.roads]), padded([r.crest for r in self.roads])
        self._bank = padded([r.bank for r in self.roads])
        self._curvature = padded([t.curvature for t in ts])
        self._kerb, self._drs = (padded([getattr(r, k) for r in self.roads]).astype(bool) for k in ("kerb", "drs"))
        self._turn = np.array([np.unwrap(np.append(a, a[0]))[-1] - a[0] for a in raw])

    def place(self, c: int, s: float, lateral: float = 0.0, speed: float = 0.0,
              heading_error: float = 0.0, track: int | None = None) -> None:
        """Put car c on the track and clear its timers."""
        if track is not None:
            self.track_id[c] = track
        t = self.tracks[self.track_id[c]]
        s = s % t.length
        self.x[c], self.y[c], heading = t.pose_at(s, lateral)
        self.heading[c], self.v[c] = heading + heading_error, speed
        self.near[c] = np.searchsorted(t.s, s, side="right") - 1
        self.steer[c] = self.load[c] = self.travelled[c] = self.t[c] = self.last_steer[c] = self.last_pedal[c] = 0.0
        self.vy[c] = self.yaw_rate[c] = self.rpm[c] = self.force[c] = 0.0
        self.drs[c] = False
        if self.wearing:
            self.wearing.renew(c)
        if self.car.dynamic:
            self.gear[c] = 1 + np.searchsorted(self._gears[:-1], speed * 60 / dynamics.SHIFT_UP_RPM)
        self.spawns[c] += 1
        p = t.project(self.x[c], self.y[c], hint_s=s)
        self.s[c], self.lateral[c] = p.s, p.lateral
        self.right[c], self.left[c] = t.widths_at(p.s)
        self.off[c] = not -self.right[c] - self.limit_beyond <= p.lateral <= self.left[c] + self.limit_beyond
        self.start[c] = 0.0 if p.s < ON_LINE_M else p.s - t.length
        self.laps[c], self.last_lap[c], self._crossed[c] = 0, np.nan, 0.0
        for effect in self.effects:
            effect.renew(self, c)

    def relocate(self, c: int) -> None:
        """After something moved car c a little (contact), find its place on the road again."""
        t = self.tracks[self.track_id[c]]
        p = t.project(self.x[c], self.y[c], hint_s=self.s[c])
        self.travelled[c] += (p.s - self.s[c] + t.length / 2) % t.length - t.length / 2
        self.s[c], self.lateral[c] = p.s, p.lateral
        self.near[c] = np.searchsorted(t.s, p.s, side="right") - 1
        self.right[c], self.left[c] = t.widths_at(p.s)
        self.off[c] = not -self.right[c] - self.limit_beyond <= p.lateral <= self.left[c] + self.limit_beyond

    def carry(self, c: int, x: float, y: float, heading: float, v: float) -> None:
        """Move a held car for one step, with its laps and clock."""
        before = self.start + self.travelled
        self.x[c], self.y[c], self.heading[c], self.v[c] = x, y, heading, v
        self.vy[c] = self.yaw_rate[c] = self.steer[c] = self.force[c] = 0.0
        self.relocate(c)
        if self.car.dynamic:
            self.gear[c], self.rpm[c] = dynamics.running_gear(self.gear[c], v, self._gears)
        laps, only = self.laps[c], np.arange(self.n_cars) == c
        self._time_laps(before, self.start + self.travelled, only)
        self.t[c] += self.dt
        if self.wearing and self.laps[c] > laps:  # the energy allowance of the new lap
            state = self.condition.state
            state.deployed[c] = state.harvested[c] = 0.0

    def step(self, actions: np.ndarray) -> np.ndarray:
        """Apply [steer, pedal] in -1..1 (steer + = left, pedal + = throttle). Returns metres gained."""
        actions = np.asarray(actions, dtype=np.float64)
        active = ~self.held if self.free_drive else ~(self.off | self.held)
        before = self.start + self.travelled
        self._advance(actions, active)
        self.last_steer, self.last_pedal = np.clip(actions[:, 0], -1, 1), np.clip(actions[:, 1], -1, 1)
        after = self.start + self.travelled
        crossed_at = self._crossed.copy()
        self._time_laps(before, after, active & ~self.off)  # a car that goes off on the line gets no lap
        if self.wearing:
            self.wearing.update(self.dt, np.abs(self.v), self.last_pedal, self.force, self._crossed != crossed_at, active)
        for effect in self.effects:
            effect.after(self, actions, active)
        self.t += self.dt * active
        return after - before

    def _advance(self, actions, active) -> None:
        place = (self.near, self.s, self.lateral, self.right, self.left, self.travelled, self.off)
        road = (self.track_id, self._n, self._length, self._cx, self._cy, self._ss, self._wr, self._wl)
        if not self.car.dynamic:
            kernel.advance(self.x, self.y, self.heading, self.v, self.steer, self.load, *place, actions, active,
                           *road, self._p, self.dt, SUBSTEPS)
            return
        state = (self.x, self.y, self.heading, self.v, self.vy, self.yaw_rate, self.steer, self.gear, self.rpm,
                 self.drs, self.load)
        drs = self.drs_allowed & self._drs[self.track_id, self.near]
        dynamics.advance(state, *place, actions, active, drs, *road, self._p, self._gears,
                         self._grip_table, self.force, self._conditions(actions), self.dt, self.car.substeps, self.limit_beyond)

    def _conditions(self, actions) -> np.ndarray:
        """`cond` with what the road does at each car's place. Slopes count along the car, not along the road."""
        col, at = dynamics.COND, (self.track_id, self.near)
        angle = self.heading - self._theta[at]
        along, across = np.cos(angle), np.sin(angle)
        slope, bank = self._slope[at], self._bank[at]
        cond = self.cond
        cond[:, col["slope"]] = slope * along + bank * across
        cond[:, col["bank"]] = bank * along - slope * across
        # A dip pushes up on the car; so does a banked bend, by the part of the cornering force the bank carries.
        speed_sq = self.v**2 + self.vy**2
        cond[:, col["heave"]] = speed_sq * (self._crest[at] * along**2 - self._curvature[at] * np.sin(bank))
        self.surface = self._surface(at)
        felt = cond.copy()
        felt[:, [col["grip_front"], col["grip_rear"]]] *= self.surface[:, None]
        if self.wearing:
            self.wearing.apply(felt, actions[:, 1])
        for effect in self.effects:
            effect.before(self, felt, actions)
        return felt

    def _surface(self, at) -> np.ndarray:
        """Mean grip of the left and right wheels: asphalt, kerb or grass. RunOff (sim/runoff.py) looks under all four."""
        if self.plain:
            return np.ones(self.n_cars)
        if self.runoff is not None:
            return self.runoff.look(self)
        half, kerb, total = 0.5 * self.car.track_width, np.where(self._kerb[at], KERB_WIDTH_M, 0.0), 0.0
        for side in (-half, half):
            place = self.lateral + side
            beyond = np.maximum(place - self.left, -place - self.right)
            total = total + np.where(beyond <= 0, 1.0, np.where(beyond <= kerb, KERB_GRIP, GRASS_GRIP))
        return total / 2

    def steer_limit(self) -> np.ndarray:
        """Road-wheel angle that full steering input asks for at each car's speed."""
        if self.car.dynamic:
            dynamics.steer_limits(self._limits, self.v, self._p, self._grip_table)
        else:
            kernel.steer_limits(self._limits, self.v, self._p)
        return self._limits

    def _time_laps(self, before, after, active) -> None:
        length = self._length[self.track_id]
        for c in np.flatnonzero(active & (after >= self.laps * length) & (after > before)):
            line = self.laps[c] * length[c] if before[c] < 0 else (self.laps[c] + 1) * length[c]
            if not before[c] < line <= after[c]:
                continue
            moment = self.t[c] + self.dt * (line - before[c]) / (after[c] - before[c])
            if line > 0:
                self.laps[c] += 1
                self.last_lap[c] = moment - self._crossed[c]
            self._crossed[c] = moment

    @property
    def lap_clock(self) -> np.ndarray:
        """Seconds since the line was last crossed (or since the spawn)."""
        return self.t - self._crossed

    def observe(self, cars: np.ndarray | None = None) -> np.ndarray:
        """What each car sees; `cars` (indices) asks for only some of them."""
        cars = np.arange(self.n_cars) if cars is None else cars
        obs = np.zeros((len(cars), self.obs_size), dtype=np.float32)
        kernel.sense(obs, cars, self._rays, self.x, self.y, self.heading, self.v, self.steer, self.load, self.near,
                     self.s, self.lateral, self.right, self.left, self.last_pedal, self.track_id, self._n,
                     self._length, self._ss, self._theta, self._turn, self._ex, self._ey, self.steer_limit(), RAY_ANGLES,
                     RAY_RANGE_M, RAY_BACK, RAY_AHEAD, LOOK_AHEAD_M)
        if self.car.dynamic:
            obs[:, OBS_SIZE:] = np.column_stack([self._sense_motion(), self._sense_road()])[cars]
        return obs

    def _sense_motion(self) -> np.ndarray:
        """What a driver feels of a slide, each scaled to about -1..1 in normal driving."""
        f, slip = self.force, dynamics.FORCE
        return np.clip(np.column_stack([
            5 * np.arctan2(self.vy, np.maximum(np.abs(self.v), 1.0)), self.yaw_rate,
            8 * f[:, slip["slip_front"]], 8 * f[:, slip["slip_rear"]],
            f[:, slip["ax"]] / (5 * GRAVITY), f[:, slip["ay"]] / (5 * GRAVITY), self.drs]), -5, 5)

    def _sense_road(self) -> np.ndarray:
        """Banking here, slopes here and ahead, crests and dips ahead (as the g they mean at this speed)."""
        k, n = self.track_id, self._n[self.track_id]
        per_m = n / self._length[k]
        ahead = lambda table, metres: table[k, (self.near + (metres * per_m).astype(int)) % n]
        return np.clip(np.column_stack(
            [5 * self._bank[k, self.near]] + [8 * ahead(self._slope, m) for m in SLOPE_AHEAD_M]
            + [ahead(self._crest, m) * self.v**2 / GRAVITY for m in CREST_AHEAD_M]), -5, 5)

    def rays(self) -> np.ndarray:
        self.observe()
        return self._rays.copy()

    def safe_speed(self, c: int, s: float) -> float:
        """Fastest speed from which the car can still follow the centreline at s."""
        k = self.track_id[c]
        return float(np.interp(s, self.tracks[k].s, cached_profile(self.names[k], self.car), period=self.tracks[k].length))
