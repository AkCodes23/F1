"""Damage, punctures and mechanical failures: BatchSim(..., effects=[..., Wheels(), Pressures(), Damage(seed=1), Ride()]).

  * `hit` (called by whoever finds the contact, such as a race): a broken nose loses front downforce, a broken floor or
    rear wing rear downforce, and a hard hit may cut a tyre. Cars that push each other for a while count as one hit;
  * kerbs: strikes above `strike_from` wear out the suspension of that wheel (needs Wheels);
  * punctures: rare on good tyres, common on worn-out ones. Pressures carries them out; without it they are ignored;
  * failures: engine, gearbox, brakes, hydraulics. Some cost power or braking, some stop the car: `stopped`, `reason`.
`repair(c)` is for a pit stop, `renew` (placing the car) makes it whole.

Luck: each failure waits for a pre-drawn amount of risk, and every car has its own generator. So a step draws nothing
unless something breaks, and what happens to one car never changes the luck of another.

Give it before Ride, which reads the downforce of each axle. Left out: debris, damage that gets worse by itself, damage
that differs left and right, and cooling lost with the nose.

[R] 2022 season: 440 starts, 38 ended by a mechanical cause, 1 in 12 (cause counts at api.jolpi.ca/ergast/f1/2022/status).
Of those 26 engine with its fuel, oil and water, 5 gearbox or differential, 4 hydraulics, 0 brakes, 3 other. It was
the first year of new rules; later seasons are listed without causes, so the total used here, 1 in 25, is [E].
[M] measured in this simulator, [E] estimate: teams publish none of these numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numba import njit

from .cooling import Cooling
from .dynamics import COND
from .effects import Effect
from .pressure import Pressures
from .telemetry import CORNERS, Channel
from .wheels import Wheels

MODES = ("engine", "gearbox", "brakes", "hydraulics")
REASONS = ("", *MODES, "suspension")     # what the numbers in `cause` mean
ENGINE, GEARBOX, BRAKES, HYDRAULICS = range(4)
SUSPENSION = REASONS.index("suspension")
RISKS = len(MODES) + len(CORNERS)          # columns of the risks: the four systems, then the four tyres
GRIP_FRONT, GRIP_REAR, POWER, DRAG = COND["grip_front"], COND["grip_rear"], COND["power"], COND["drag"]
LIFT_FRONT, LIFT_REAR = COND["lift_front"], COND["lift_rear"]
BRAKE_FRONT, BRAKE_REAR = COND["brake_front"], COND["brake_rear"]
SAME_CONTACT_S = 1.0                     # touches closer together than this are one contact [E]
SHARES = ("stops", "limp_power", "limp_gearbox", "limp_hydraulics", "limp_brakes", "nose_worth")
LOSSES = ("nose_loss", "floor_loss", "hit_drag", "suspension_loss")


@dataclass(frozen=True)
class DamageParams:
    # Failures per km, those that stop the car and those that do not. 305 km * their sum * `stops` = 1 in 25
    engine: float = 1.6e-4
    gearbox: float = 3.0e-5
    brakes: float = 1.1e-5
    hydraulics: float = 2.2e-5
    stops: float = 0.6               # share of failures that stop the car [E]
    hot_engine: float = 0.2          # more engine failures per C above the limit of Cooling [E]
    limp_power: float = 0.8          # share of power left by an engine that failed but runs [E]
    limp_gearbox: float = 0.9        # the same for a gearbox [E]
    limp_hydraulics: float = 0.95    # and for hydraulics [E]
    limp_brakes: float = 0.6         # share of the braking left [E]
    # Contact, by closing speed
    hit_from: float = 2.0            # m/s below which nothing breaks; most touches in traffic are 1 to 3 [M]
    hit_full: float = 14.0           # m/s that breaks all there is to break: HARD_HIT of race/race.py
    nose_loss: float = 0.5           # share of the front downforce lost with the whole nose [E]
    floor_loss: float = 0.25         # share of the rear downforce lost with floor and rear wing broken [E]
    hit_drag: float = 0.05           # more drag from either, fully broken [E]
    nose_worth: float = 0.15         # damage from which a stop replaces the nose [E]
    nose_change_s: float = 7.0       # s longer than a normal stop [E]
    # Kerbs
    strike_from: float = 6000.0      # N on one wheel; clean laps reach 5350, a whole kerb at once is 7500 [M]
    strike_life: float = 1500.0      # N s above that until the suspension breaks, about 30 hard strikes [E]
    suspension_loss: float = 0.3     # share of an axle's grip lost with both its wheels worn out [E]
    # Punctures
    puncture: float = 1.0e-5         # per km and tyre on any tyre, about 1 in 4 races for 20 cars [E]
    worn_puncture: float = 2.0e-4    # per km on a tyre at wear 1; a field that stops at wear 1 gets about 1 in 2 races [E]
    hit_puncture: float = 0.03       # risk for each tyre at the end that was hit, per m/s above `hit_puncture_from` [E]
    hit_puncture_from: float = 5.0   # m/s [E]
    puncture_s: float = 6.0          # s in which two thirds of the gas is gone [E]

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{f.name} must be a number of at least zero, got {value}")
        for name in SHARES:
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be at most 1")
        for name in LOSSES:
            if getattr(self, name) >= 1:
                raise ValueError(f"{name} must be below 1")
        if self.hit_full <= self.hit_from:
            raise ValueError("hit_full must be above hit_from")
        if self.strike_life == 0 or self.puncture_s == 0:
            raise ValueError("strike_life and puncture_s must be above zero")


@njit(cache=True)
def weaken(cond, nose, floor, suspension, failed, stopped, limp, p):
    """Works the damage into `cond`. Every factor of a whole car is exactly 1."""
    nose_loss, floor_loss, hit_drag, suspension_loss, limp_brakes = p
    for c in range(len(cond)):
        cond[c, LIFT_FRONT] *= 1 - nose_loss * nose[c]
        cond[c, LIFT_REAR] *= 1 - floor_loss * floor[c]
        cond[c, DRAG] *= 1 + hit_drag * (nose[c] + floor[c])
        cond[c, GRIP_FRONT] *= 1 - suspension_loss * ((1 - suspension[c, 0]) + (1 - suspension[c, 1])) / 2
        cond[c, GRIP_REAR] *= 1 - suspension_loss * ((1 - suspension[c, 2]) + (1 - suspension[c, 3])) / 2
        left = 1.0
        for k in range(len(limp)):
            left *= limp[k] if failed[c, k] else 1.0
        cond[c, POWER] *= 0.0 if stopped[c] else left
        brakes = limp_brakes if failed[c, BRAKES] else 1.0
        cond[c, BRAKE_FRONT] *= brakes
        cond[c, BRAKE_REAR] *= brakes


@njit(cache=True)
def steep(wear):
    """wear^16: how steeply punctures rise with wear, 35 times from 0.8 to 1.0 [E]. Four squares are far quicker than a power."""
    for _ in range(4):
        wear = wear * wear
    return wear


@njit(cache=True)
def add_risk(risk, limit, driving, v, dt, rate, hot, coolant, hot_from, puncture, worn_puncture, wear, uneven):
    """Risk of the distance driven. True when something is due to break. `uneven`: wear of left tyres above their axle's."""
    due = False
    for c in range(len(driving)):
        if not driving[c]:
            continue
        km = abs(v[c]) * dt / 1000
        for k in range(RISKS):
            if k < len(rate):
                each = rate[k]
                if k == ENGINE:
                    each = each * (1 + hot * max(coolant[c] - hot_from, 0.0))
            else:
                wheel = k - len(rate)
                axle = wheel // 2
                worn = wear[axle][c] + (uneven[c, axle] if wheel % 2 == 0 else -uneven[c, axle])
                each = puncture + worn_puncture * steep(max(worn, 0.0))
            risk[c, k] += km * each
            due |= risk[c, k] > limit[c, k]
    return due


@njit(cache=True)
def end_contacts(hardest, apart, dt):
    for c in range(len(apart)):
        apart[c] += dt
        if apart[c] > SAME_CONTACT_S:
            hardest[c, 0] = hardest[c, 1] = 0.0


@njit(cache=True)
def wear_suspension(suspension, stopped, cause, strike, driving, dt, strike_from, strike_life):
    for c in range(len(driving)):
        for w in range(4):
            if driving[c] and strike[c, w] > strike_from:
                suspension[c, w] = max(suspension[c, w] - (strike[c, w] - strike_from) * dt / strike_life, 0.0)
                if suspension[c, w] == 0:
                    stopped[c], cause[c] = True, SUSPENSION


class Damage(Effect):
    """Arrays per wheel are (n_cars, 4) in the order FL, FR, RL, RR."""

    def __init__(self, params: DamageParams = DamageParams(), seed: int = 0):
        self.params, self.seed = params, seed

    def bind(self, sim) -> None:
        n, p = sim.n_cars, self.params
        find = lambda kind: next((e for e in sim.effects if isinstance(e, kind)), None)
        self._wheels, self._pressures, self._cooling = find(Wheels), find(Pressures), find(Cooling)
        self._luck = [np.random.default_rng(s) for s in np.random.SeedSequence(self.seed).spawn(n)]
        self.nose, self.floor = np.zeros(n), np.zeros(n)       # 0 whole .. 1 all broken
        self.suspension = np.ones((n, len(CORNERS)))             # 1 new .. 0 broken
        self.failed = np.zeros((n, len(MODES)), dtype=bool)    # systems that have failed, whether or not the car goes on
        self.stopped = np.zeros(n, dtype=bool)
        self.cause = np.zeros(n, dtype=np.int64)               # last failure, see REASONS
        self._risk, self._limit = np.zeros((n, RISKS)), np.full((n, RISKS), np.inf)
        self._hardest, self._apart = np.zeros((n, 2)), np.zeros(n)  # m/s of this contact at nose and rear, s since it
        self._rate = np.array([p.engine, p.gearbox, p.brakes, p.hydraulics])
        self._losses = p.nose_loss, p.floor_loss, p.hit_drag, p.suspension_loss, p.limp_brakes
        self._no_wear, self._even = np.zeros(n), np.zeros((n, 2))  # for simulations without tyre model or Wheels
        self._limp = np.array([p.limp_power, p.limp_gearbox, 1.0, p.limp_hydraulics])

    def renew(self, sim, c: int) -> None:
        self.nose[c] = self.floor[c] = self._risk[c] = self._hardest[c] = self._apart[c] = 0.0
        self.suspension[c], self.failed[c], self.stopped[c], self.cause[c] = 1.0, False, False, 0
        self._limit[c] = self._luck[c].exponential(size=RISKS)

    def hasten(self, c: int, mode: int, times: float) -> None:
        """The next failure of this kind in car c comes as if it were so many times as likely per km (engine_age.py)."""
        self._limit[c, mode] /= times

    # ---------------------------------------------------------------- what others report

    def hit(self, cars: np.ndarray, severity: np.ndarray, front: np.ndarray) -> None:
        """Contact: indices of the cars, closing speed (m/s) and whether each was hit at its front, one of each per car."""
        cars, severity, front = np.asarray(cars), np.asarray(severity, dtype=float), np.asarray(front, dtype=bool)
        if not cars.shape == severity.shape == front.shape or cars.ndim != 1:
            raise ValueError("hit needs one severity and one side for every car")
        if len(cars) == 0:
            return
        if not np.issubdtype(cars.dtype, np.integer):
            raise ValueError("cars must be indices")
        if not (np.isfinite(severity) & (severity >= 0)).all():
            raise ValueError("severity must be a number of at least zero")
        hardest = self._hardest.copy()
        np.maximum.at(hardest, (cars, np.where(front, 0, 1)), severity)
        broken = self._broken_by(hardest) - self._broken_by(self._hardest)  # what this step adds to the same contact
        self.nose, self.floor = np.minimum(self.nose + broken[:, 0], 1.0), np.minimum(self.floor + broken[:, 1], 1.0)
        cut = self._cut_by(hardest) - self._cut_by(self._hardest)
        self._risk[:, len(MODES):] += cut[:, [0, 0, 1, 1]]
        self._hardest = hardest
        self._apart[cars] = 0.0

    def _broken_by(self, severity: np.ndarray) -> np.ndarray:
        p = self.params
        return np.clip((severity - p.hit_from) / (p.hit_full - p.hit_from), 0, 1)

    def _cut_by(self, severity: np.ndarray) -> np.ndarray:
        p = self.params
        return p.hit_puncture * np.maximum(np.minimum(severity, p.hit_full) - p.hit_puncture_from, 0.0)

    def repair(self, c: int) -> float:
        """A pit stop replaces a nose that is worth it. Returns the extra seconds; everything else stays as it is."""
        if self.nose[c] < self.params.nose_worth or self.nose[c] == 0:
            return 0.0
        self.nose[c] = 0.0
        return self.params.nose_change_s

    # ---------------------------------------------------------------- every step

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        weaken(cond, self.nose, self.floor, self.suspension, self.failed, self.stopped, self._limp, self._losses)

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        driving = active & ~self.stopped
        end_contacts(self._hardest, self._apart, sim.dt)
        due = self._wait(sim, driving)
        if self._wheels is not None:
            wear_suspension(self.suspension, self.stopped, self.cause, self._wheels.strike, driving, sim.dt,
                            self.params.strike_from, self.params.strike_life)
        if due:
            for c, k in zip(*np.nonzero((self._risk > self._limit) & driving[:, None])):  # over what breaks now, not over cars
                self._break(int(c), int(k))

    def _wait(self, sim, driving: np.ndarray) -> bool:
        """Adds the risk of this step. True when something is due to break."""
        p, cooling, state = self.params, self._cooling, sim.condition and sim.condition.state
        tyres_wear = self._pressures is not None and state is not None
        return add_risk(
            self._risk, self._limit, driving, sim.v, sim.dt, self._rate, p.hot_engine,
            self._no_wear if cooling is None else cooling.coolant, np.inf if cooling is None else cooling.params.limit,
            p.puncture, p.worn_puncture, (state.wear_front, state.wear_rear) if tyres_wear else (self._no_wear, self._no_wear),
            self._wheels._d_wear if tyres_wear and self._wheels is not None else self._even)

    def _break(self, c: int, k: int) -> None:
        luck = self._luck[c]
        self._risk[c, k], self._limit[c, k] = 0.0, luck.exponential()
        if k >= len(MODES):
            if self._pressures is not None:
                self._pressures.puncture(c, k - len(MODES), self.params.puncture_s)
            return
        self.stopped[c] |= bool(self.failed[c, k] or luck.random() < self.params.stops)  # a second failure is the end
        self.failed[c, k], self.cause[c] = True, k + 1

    # ---------------------------------------------------------------- what can be read

    @property
    def reason(self) -> tuple[str, ...]:
        """Why each car stopped, "" for those that go on."""
        return tuple(REASONS[k] if stopped else "" for k, stopped in zip(self.cause, self.stopped))

    def channels(self) -> tuple:
        about = ", ".join(f"{i} {name}" for i, name in enumerate(REASONS) if name)
        listed = [
            Channel("damage_nose", "damage", "%", "front wing broken", lambda p: 100 * self.nose),
            Channel("damage_floor", "damage", "%", "floor and rear wing broken", lambda p: 100 * self.floor),
            Channel("failure", "damage", "", f"last thing that failed: 0 nothing, {about}", lambda p: self.cause),
            Channel("car_stopped", "damage", "", "1 when a failure has stopped the car", lambda p: self.stopped)]
        if self._wheels is not None:
            listed += [Channel(f"suspension_{corner}", "damage", "%", f"{name} suspension left",
                               lambda p, i=i: 100 * self.suspension[:, i]) for i, (corner, name) in enumerate(CORNERS.items())]
        return tuple(listed)
