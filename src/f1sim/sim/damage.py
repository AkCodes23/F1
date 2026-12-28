"""Damage, punctures and mechanical failures: BatchSim(..., effects=[..., Wheels(), Pressures(), Damage(seed=1), Ride()]).

  * `hit` (called by whoever finds the contact, such as a race): a broken nose loses front downforce, a broken floor or
    rear wing rear downforce, and a hard hit may cut a tyre. Cars that push each other for a while count as one hit;
    With `crash` (race cars of 2025) `struck` does this instead, by the part that was touched: see crash.py;
  * kerbs: strikes above `strike_from` wear out the suspension of that wheel (needs Wheels);
  * punctures: rare on good tyres, common on worn-out ones. Pressures carries them out; without it they are ignored;
  * failures: engine, gearbox, brakes, hydraulics. Some cost power or braking, some stop the car: `stopped`, `reason`.
`repair(c)` is for a pit stop, `renew` (placing the car) makes it whole.

Luck: each failure waits for a pre-drawn amount of risk, and every car has its own generator. So a step draws nothing
unless something breaks, and what happens to one car never changes the luck of another.

With `sided` (off by default) the side that was hit breaks first, see UNEVEN: the same damage as a whole, but the car leans
off its broken side, holds better in bends to one side than to the other, and pulls.

Give it before Ride, which reads the downforce of each axle. Left out: debris, damage that gets worse by itself, and cooling
lost with the nose.

[R] 2022 season: 440 starts, 38 ended by a mechanical cause, 1 in 12 (cause counts at api.jolpi.ca/ergast/f1/2022/status).
Of those 26 engine with its fuel, oil and water, 5 gearbox or differential, 4 hydraulics, 0 brakes, 3 other. It was
the first year of new rules; later seasons are listed without causes, so the total used here, 1 in 25, is [E].
[M] measured in this simulator, [E] estimate: teams publish none of these numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numba import njit

from f1sim.car.dynamic import AIR_DENSITY

from .cooling import Cooling
from .crash import PARTS, CrashParams, parts_hit
from .dynamics import COND
from .effects import Effect
from .pressure import Pressures
from .telemetry import CORNERS, Channel
from .wheels import Wheels

MODES = ("engine", "gearbox", "brakes", "hydraulics")
REASONS = ("", *MODES, "suspension", "crash damage")     # what the numbers in `cause` mean
ENGINE, GEARBOX, BRAKES, HYDRAULICS = range(4)
SUSPENSION, CRASH = REASONS.index("suspension"), REASONS.index("crash damage")
RISKS = len(MODES) + len(CORNERS)          # columns of the risks: the four systems, then the four tyres
GRIP_FRONT, GRIP_REAR, POWER, DRAG = COND["grip_front"], COND["grip_rear"], COND["power"], COND["drag"]
LIFT_FRONT, LIFT_REAR = COND["lift_front"], COND["lift_rear"]
BRAKE_FRONT, BRAKE_REAR = COND["brake_front"], COND["brake_rear"]
SIDE_PUSH, YAW_PUSH = COND["side_push"], COND["yaw_push"]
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
    # Left and right
    sided: bool = False              # damage that differs left and right
    wing_arm: float = 0.5            # m from the middle of the car to the middle of half a front wing, 2 m wide [E]
    floor_arm: float = 0.4           # m, the same for half a floor and rear wing [E]
    camber_pull: float = 0.06        # N to the inside per N on a tyre: 3.5 degrees of camber, thrust of 1 per rad [E]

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


# UNEVEN: the left half has lost nose + nose_side of what it had, the right half nose - nose_side, so together it is `nose` again.
@njit(cache=True)
def pull_aside(cond, tilt, nose_side, floor_side, v, lift_area, aero_front, drag_area, track_width, cg_to_front, p):
    """The broken side presses less [P]: the wheels on the other side carry more of the axle (Wheels.tilt), which costs grip in
    bends that load them anyway. Cambered front tyres push inwards as they are loaded, so the more loaded one wins, and what
    hangs off the broken side drags: both turn the car towards the broken side."""
    nose_loss, floor_loss, hit_drag, wing_arm, floor_arm, camber = p
    for c in range(len(v)):
        press = 0.5 * AIR_DENSITY * v[c] ** 2
        front = press * lift_area * aero_front * cond[c, LIFT_FRONT] * nose_loss * nose_side[c]   # N, right half above left
        rear = press * lift_area * (1 - aero_front) * cond[c, LIFT_REAR] * floor_loss * floor_side[c]
        tilt[c, 0], tilt[c, 1] = front * wing_arm / track_width, rear * floor_arm / track_width
        push = camber * 2 * tilt[c, 0]
        cond[c, SIDE_PUSH] += push
        cond[c, YAW_PUSH] += push * cg_to_front
        cond[c, YAW_PUSH] += press * drag_area * hit_drag * (wing_arm * nose_side[c] + floor_arm * floor_side[c])


def struck_side(before: tuple, after: tuple, front: np.ndarray, mass, inertia: float, half_length: float,
                half_width: float) -> np.ndarray:
    """Where a car was hit, from -1 (its right edge) to 1 (left): from the change of its speeds (forward, left, turning) [P]."""
    ahead, left, turn = (np.asarray(b, dtype=float) - np.asarray(a, dtype=float) for a, b in zip(before, after))
    lever = np.where(front, half_length, -half_length)
    along, across = mass * ahead, mass * left
    # inertia x turn = lever x across - side x along, solved for the side
    straight = (lever * across - inertia * turn) * along / np.maximum(along**2, 1e-6)
    glancing = np.abs(across) > np.abs(along)      # pushed sideways: it was hit on the side it moves away from
    return np.clip(np.where(glancing, -np.sign(across), straight / half_width), -1.0, 1.0)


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

    def __init__(self, params: DamageParams = DamageParams(), seed: int = 0, crash: CrashParams | None = None):
        self.params, self.seed, self.crash = params, seed, crash

    def bind(self, sim) -> None:
        n, p = sim.n_cars, self.params
        find = lambda kind: next((e for e in sim.effects if isinstance(e, kind)), None)
        self._wheels, self._pressures, self._cooling = find(Wheels), find(Pressures), find(Cooling)
        self._luck = [np.random.default_rng(s) for s in np.random.SeedSequence(self.seed).spawn(n)]
        self.nose, self.floor = np.zeros(n), np.zeros(n)       # 0 whole .. 1 all broken
        self.nose_side, self.floor_side = np.zeros(n), np.zeros(n)  # how much more is broken on the left, over two; `sided` only
        self._tilt = np.zeros((n, 2)) if self._wheels is None else self._wheels.tilt
        self.suspension = np.ones((n, len(CORNERS)))             # 1 new .. 0 broken
        self.failed = np.zeros((n, len(MODES)), dtype=bool)    # systems that have failed, whether or not the car goes on
        self.stopped = np.zeros(n, dtype=bool)
        self.cause = np.zeros(n, dtype=np.int64)               # last failure, see REASONS
        self._risk, self._limit = np.zeros((n, RISKS)), np.full((n, RISKS), np.inf)
        self._hardest, self._apart = np.zeros((n, 2)), np.zeros(n)  # m/s of this contact at nose and rear, s since it
        self._crushed, self._cut = np.zeros((n, PARTS)), np.zeros((n, 4))  # m/s of this contact at each part and tyre; `crash` only
        self._rate = np.array([p.engine, p.gearbox, p.brakes, p.hydraulics])
        self._losses = p.nose_loss, p.floor_loss, p.hit_drag, p.suspension_loss, p.limp_brakes
        self._no_wear, self._even = np.zeros(n), np.zeros((n, 2))  # for simulations without tyre model or Wheels
        self._limp = np.array([p.limp_power, p.limp_gearbox, 1.0, p.limp_hydraulics])

    def renew(self, sim, c: int) -> None:
        self.nose_side[c] = self.floor_side[c] = 0.0
        self.nose[c] = self.floor[c] = self._risk[c] = self._hardest[c] = self._apart[c] = 0.0
        self._crushed[c] = self._cut[c] = 0.0
        self.suspension[c], self.failed[c], self.stopped[c], self.cause[c] = 1.0, False, False, 0
        self._limit[c] = self._luck[c].exponential(size=RISKS)

    def hasten(self, c: int, mode: int, times: float) -> None:
        """The next failure of this kind in car c comes as if it were so many times as likely per km (engine_age.py)."""
        self._limit[c, mode] /= times

    # ---------------------------------------------------------------- what others report

    def hit(self, cars: np.ndarray, severity: np.ndarray, front: np.ndarray, side: np.ndarray | None = None) -> None:
        """Contact: indices of the cars, closing speed (m/s) and whether each was hit at its front, one of each per car.
        `side`: where across the car, -1 right .. 1 left (struck_side); only counts with `sided`."""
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
        if self.params.sided and side is not None:
            self._lean(cars, np.asarray(side, dtype=float), broken)
        cut = self._cut_by(hardest) - self._cut_by(self._hardest)
        self._risk[:, len(MODES):] += cut[:, [0, 0, 1, 1]]
        self._hardest = hardest
        self._apart[cars] = 0.0

    def struck(self, sim, cars: np.ndarray, touch: np.ndarray, wall: bool = False) -> None:
        """Contact, for `crash`: indices of the cars and a row of race/contact.py TOUCH for each. `wall`: with a barrier."""
        p, car = self.crash, sim.car
        broken = np.zeros((len(self.nose), 2))
        for c, (crush, ahead, left, along) in zip(cars, touch):
            parts, tyres = parts_hit(p, crush, ahead, left, along, wall, car.cg_to_front, car.cg_to_front - car.wheelbase, car.width / 2)
            parts, tyres = np.maximum(parts, self._crushed[c]), np.maximum(tyres, self._cut[c])  # one contact counts once, at its hardest
            new = p.broken(parts) - p.broken(self._crushed[c])
            self._risk[c, len(MODES):] += p.risk(tyres) - p.risk(self._cut[c])
            self._crushed[c], self._cut[c], self._apart[c] = parts, tyres, 0.0
            broken[c] = new[:2]
            self.nose[c], self.floor[c] = min(self.nose[c] + new[0], 1.0), min(self.floor[c] + new[1], 1.0)
            self.suspension[c] = np.maximum(self.suspension[c] - new[2:], 0.0)
            if not self.stopped[c] and (self.suspension[c].min() == 0 or self.floor[c] == 1):
                self.stopped[c], self.cause[c] = True, CRASH
        if self.params.sided:
            self._lean(cars, touch[:, 2] / (car.width / 2), broken)

    @property
    def urgent(self) -> np.ndarray:
        """Cars whose nose cannot wait for the next planned stop."""
        return self.nose >= max(self.params.nose_worth if self.crash is None else self.crash.nose_urgent, 1e-9)

    def _lean(self, cars: np.ndarray, side: np.ndarray, broken: np.ndarray) -> None:
        """The side that was hit takes more of what broke, as far as there is anything left to break there."""
        where = np.zeros(len(self.nose))
        where[cars] = np.clip(np.nan_to_num(side), -1, 1)
        for kind, uneven, new in ((self.nose, self.nose_side, broken[:, 0]), (self.floor, self.floor_side, broken[:, 1])):
            most = np.minimum(kind, 1 - kind)
            uneven[:] = np.clip(uneven + where * new, -most, most)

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
        self.nose[c] = self.nose_side[c] = 0.0
        return self.params.nose_change_s

    # ---------------------------------------------------------------- every step

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        if self.params.sided:
            self._pull(sim, cond)
        nose, floor, _, _, suspension = self.felt()
        weaken(cond, nose, floor, suspension, self.failed, self.stopped, self._limp, self._losses)

    def felt(self) -> tuple:
        """nose, floor, nose_side, floor_side and suspension as the car feels them. With `crash` a loss grows with the square of what is
        broken, for each half of a wing and each wheel: scratched ends cost little, see crash.py."""
        if self.crash is None:
            return self.nose, self.floor, self.nose_side, self.floor_side, self.suspension
        return (self.nose**2 + self.nose_side**2, self.floor**2 + self.floor_side**2, 2 * self.nose * self.nose_side,
                2 * self.floor * self.floor_side, 1 - (1 - self.suspension) ** 2)

    def _pull(self, sim, cond: np.ndarray) -> None:
        p, car = self.params, sim.car
        _, _, nose_side, floor_side, _ = self.felt()
        pull_aside(cond, self._tilt, nose_side, floor_side, sim.v, car.lift_area, car.aero_front, car.drag_area,
                   car.track_width, car.cg_to_front, (p.nose_loss, p.floor_loss, p.hit_drag, p.wing_arm, p.floor_arm, p.camber_pull))

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        driving = active & ~self.stopped
        end_contacts(self._hardest, self._apart, sim.dt)
        if self.crash is not None:
            over = self._apart > SAME_CONTACT_S
            self._crushed[over] = self._cut[over] = 0.0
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
