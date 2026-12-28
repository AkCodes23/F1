"""Four wheels for the dynamic car: BatchSim(..., effects=[..., Wheels(), Ride()]).

The compiled step knows two axles. It moves the same weight from the inner to the outer wheel on both, and takes the
mean of the road's grip left and right. This effect adds what differs from that:
  * the stiffer axle in roll takes more of the sideways weight transfer and loses grip to the other: `roll_front` is the
    set-up knob for understeer and oversteer (anti-roll bars). At 0.5, the fitted car, it changes nothing;
  * grass or a kerb counts for as much as the wheel on it carries;
  * a kerb under one side hits those wheels and takes load off the other side until the body has followed;
  * outer tyres slide with more load, so they run hotter and wear faster. The mean of an axle stays exactly what
    car/condition.py says: only the difference between its two tyres is worked out here, with the same equations [P].

Order in `effects`: after the weather, before Ride. Ride lifts an axle by the mean of its two kerbs, this effect adds
the difference; with `body_roll` the two make a car on four corners (sim/body_roll.py). Left out: a car with unequal grip
left and right is not turned by it, graining is the same on both tyres of an axle, and cambers and toe angles do not exist.

[P] physics, [E] estimate. No team publishes these numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from f1sim.car.condition_kernel import flexing, tyre_grip
from f1sim.car.dynamic import LOAD_REFERENCE, MIN_AXLE_LOAD
from f1sim.track.road import GRASS_GRIP, KERB_GRIP, KERB_WIDTH_M

from . import kernel
from .body_roll import Roll, roll_body, roll_numbers
from .dynamics import COND, FORCE
from .effects import Effect
from .wearing import ROLLING_SLIP

FL, FR, RL, RR = range(4)
GRIP_FRONT, GRIP_REAR, EXTRA_MASS, YAW_PUSH = (COND[k] for k in ("grip_front", "grip_rear", "extra_mass", "yaw_push"))
LOAD_FRONT, LOAD_REAR, AY = FORCE["load_front"], FORCE["load_rear"], FORCE["ay"]
SLIDE_FRONT, SLIDE_REAR, ENGINE_W = FORCE["friction_front_w"], FORCE["friction_rear_w"], FORCE["engine_w"]
BRAKE_FRONT_W, BRAKE_REAR_W = FORCE["brake_front_w"], FORCE["brake_rear_w"]
ROLL_RANGE = (0.35, 0.65)            # share of the front axle [E]


@dataclass(frozen=True)
class WheelParams:
    roll_front: float = 0.5          # share of the sideways weight transfer taken by the front axle
    kerb_height: float = 0.03        # m at the outer edge, as RideParams.kerb_height [E]
    kerb_stiff: float = 2.5e5        # N/m of one wheel: tyre and spring in series [E]
    settle_s: float = 0.10           # s until the body has mostly followed a wheel that was lifted [E]
    split_yaw: bool = False          # asymmetric left/right longitudinal grip creates yaw torque [P]
    body_roll: bool = False          # the body rolls on four corners (body_roll.py) instead of following in `settle_s` [P]
    roll_stiffness: float = 1.2e6    # N m/rad, as RideParams.roll_stiffness; the rest is for `body_roll` only [E]
    roll_inertia: float = 150.0      # kg m^2: 800 kg within about 0.43 m of the roll axis [E]
    roll_damping: float = 0.3        # of critical [E]
    kerb_climb: float = 1.0          # m, as RideParams.kerb_climb [E]

    def __post_init__(self):
        _check_roll(self.roll_front)
        for name in ("kerb_height", "kerb_stiff"):
            if not 0 <= getattr(self, name) < np.inf:
                raise ValueError(f"{name} must be a number of at least zero")
        for name in ("settle_s", "roll_stiffness", "roll_inertia", "roll_damping", "kerb_climb"):
            if not 0 < getattr(self, name) < np.inf:
                raise ValueError(f"{name} must be above zero")


def _check_roll(share: float) -> None:
    if not ROLL_RANGE[0] <= share <= ROLL_RANGE[1]:  # also catches NaN
        raise ValueError(f"roll_front must be between {ROLL_RANGE[0]} and {ROLL_RANGE[1]}, got {share}")


class Build(NamedTuple):
    """Numbers of the car and WheelParams that the compiled functions need."""
    arms: np.ndarray                 # m, front and rear axle ahead of the centre of mass
    mu: np.ndarray                   # front, rear
    mu_load: float
    mass: float
    cg_height: float
    track_width: float
    kerb_height: float
    kerb_stiff: float


@njit(cache=True)
def _under_wheels(c, grip, rise, track_id, near, heading, lateral, left, right, theta, kerb, n, length, known, b):
    """Fills `grip` (share of the asphalt's, as BatchSim._surface) and `rise` (m of kerb) for every wheel.
    `known`: sim/runoff.py has filled both already."""
    if known:
        return
    t, half = track_id[c], 0.5 * b.track_width
    angle = heading[c] - theta[t, near[c]]
    along, across = np.cos(angle), np.sin(angle)
    width = KERB_WIDTH_M if kerb[t, near[c]] else 0.0
    for i in range(2):
        station = (near[c] + int(np.floor(b.arms[i] * along * n[t] / length[t] + 0.5))) % n[t]
        for k in range(2):
            side = half if k == 0 else -half
            place = lateral[c] + side
            beyond = max(place - left[c], -place - right[c])
            grip[c, 2 * i + k] = 1.0 if beyond <= 0 else KERB_GRIP if beyond <= width else GRASS_GRIP
            place = lateral[c] + b.arms[i] * across + side * along
            beyond = max(place - left[c], -place - right[c]) / KERB_WIDTH_M
            rise[c, 2 * i + k] = b.kerb_height * beyond if kerb[t, station] and 0 < beyond <= 1 else 0.0


@njit(cache=True)
def _share_loads(c, factor, load, share_left, strike, worst, followed, grip, rise, roll_front, force, cond, settle, b,
                 rolling, lean, edge, rolled, tilt, v, r):
    """Splits the axle loads of the last step. `factor`: grip of each axle against an equal split of the roll on a road
    that is the same left and right. `rolling`: by body_roll.py. `tilt`: N that uneven wings put on each axle's right wheel."""
    for w in range(4):               # the wheel goes up at once, the body follows
        strike[c, w] = b.kerb_stiff * max(rise[c, w] - followed[c, w], 0.0)
        worst[c, w] = max(worst[c, w], strike[c, w])
        followed[c, w] += (rise[c, w] - followed[c, w]) * settle
    whole = (b.mass + cond[c, EXTRA_MASS]) * force[c, AY] * b.cg_height / b.track_width  # + onto the right wheels
    if rolling:
        roll_body(c, lean, edge, rolled, rise, roll_front[c], whole * b.track_width, abs(v[c]), b.track_width, r)
    for i in range(2):
        left, right = 2 * i, 2 * i + 1
        axle = max(force[c, LOAD_FRONT if i == 0 else LOAD_REAR], MIN_AXLE_LOAD)
        usual = min(abs(0.5 * whole), axle / 2)
        if rolling:
            moved = rolled[c, i]
        else:
            kicked = 0.5 * (strike[c, left] - strike[c, right])
            moved = whole * (roll_front[c] if i == 0 else 1 - roll_front[c]) - kicked
        moved = min(max(moved + tilt[c, i], -axle / 2), axle / 2)
        share = share_left[c, i] = 0.5 - moved / axle
        load[c, left], load[c, right] = axle * share, axle * (1 - share)
        most = (b.mu[i] + b.mu_load * LOAD_REFERENCE) * axle - b.mu_load * axle**2 / 2  # as dynamics.axle_grip
        held = max(most - 2 * b.mu_load * moved**2, 1.0) / max(most - 2 * b.mu_load * usual**2, 1.0)
        road = share * grip[c, left] + (1 - share) * grip[c, right]
        factor[c, i] = held * road / ((grip[c, left] + grip[c, right]) / 2)


@njit(cache=True, parallel=True)
def load_wheels(factor, load, share_left, strike, worst, followed, grip, rise, roll_front, force, cond, settle, b,
                plain, track_id, near, heading, lateral, left, right, theta, kerb, n, length, known, many,
                rolling, lean, edge, rolled, tilt, v, r):
    """Road and load of every wheel, see the two functions above. On a `plain` road `grip` and `rise` stay as they are."""
    if many:
        for c in prange(len(cond)):
            if not plain:
                _under_wheels(c, grip, rise, track_id, near, heading, lateral, left, right, theta, kerb, n, length, known, b)
            _share_loads(c, factor, load, share_left, strike, worst, followed, grip, rise, roll_front, force, cond, settle, b,
                         rolling, lean, edge, rolled, tilt, v, r)
    else:
        for c in range(len(cond)):
            if not plain:
                _under_wheels(c, grip, rise, track_id, near, heading, lateral, left, right, theta, kerb, n, length, known, b)
            _share_loads(c, factor, load, share_left, strike, worst, followed, grip, rise, roll_front, force, cond, settle, b,
                         rolling, lean, edge, rolled, tilt, v, r)


@njit(cache=True)
def tyre_ratio(out, share_left, d_surface, d_core, d_wear, wear_then, driven, surface, core, wear, grain, kind, distance,
               table):
    """Fills `out`: grip of each axle from its two tyres, against one axle with the mean of both. New tyres are equal."""
    for c in range(len(kind)):
        if distance[c] < driven[c]:  # a pit stop since the last step
            d_surface[c] = d_core[c] = d_wear[c] = wear_then[c] = 0.0
            driven[c] = 0.0
        p = table[c]
        for i in range(2):
            if p.neutral != 0:
                out[c, i] = 1.0
                continue
            warm, inner, worn, torn = surface[i][c], core[i][c], wear[i][c], grain[i][c]
            mean = tyre_grip(warm, inner, worn, torn, kind[c], i, p)
            left = tyre_grip(warm + d_surface[c, i], inner + d_core[c, i], worn + d_wear[c, i], torn, kind[c], i, p)
            right = tyre_grip(warm - d_surface[c, i], inner - d_core[c, i], worn - d_wear[c, i], torn, kind[c], i, p)
            out[c, i] = (share_left[c, i] * left + (1 - share_left[c, i]) * right) / mean


@njit(cache=True)
def _pulls_apart(along, across, axle, mu, left, right):
    """N that the right tyre of an axle pushes forwards more than the left one. Brakes and an open differential push both alike [P] until
    one of them slides; what it cannot hold goes to the other, as the axle as a whole does what the car's model says.
    `along`, `across`: N on the axle; `left`, `right`: grip of the ground under each tyre."""
    if left == right or left + right <= 0:
        return 0.0
    turning = min(across / (mu * axle * (left + right) / 2), 0.98)  # share of the grip that cornering takes from both
    weak = min(abs(along) / 2, mu * axle / 2 * min(left, right) * np.sqrt(1 - turning**2))
    apart = abs(along) - 2 * weak
    return np.sign(along) * (apart if right > left else -apart)


@njit(cache=True)
def add_split_yaw(cond, grip, force, v, b):
    """Adds the yaw torque (N m) of a car that brakes or drives with better ground on one side."""
    for c in range(len(cond)):
        speed, whole = max(abs(v[c]), 1.0), b.mass + cond[c, EXTRA_MASS]
        front, rear = max(force[c, LOAD_FRONT], MIN_AXLE_LOAD), max(force[c, LOAD_REAR], MIN_AXLE_LOAD)
        across = whole * abs(force[c, AY]) / (front + rear)
        apart = _pulls_apart(-force[c, BRAKE_FRONT_W] / speed, across * front, front, b.mu[0], grip[c, FL], grip[c, FR])
        apart += _pulls_apart((force[c, ENGINE_W] - force[c, BRAKE_REAR_W]) / speed, across * rear, rear, b.mu[1], grip[c, RL], grip[c, RR])
        cond[c, YAW_PUSH] += b.track_width / 2 * apart


@njit(cache=True)
def work_in(cond, factor, ratio):
    for c in range(len(cond)):
        cond[c, GRIP_FRONT] *= factor[c, 0] * ratio[c, 0]
        cond[c, GRIP_REAR] *= factor[c, 1] * ratio[c, 1]


@njit(cache=True)
def use_tyres(d_surface, d_core, d_wear, wear_then, driven, share_left, wear, distance, force, v, wetness, active, table, dt):
    """Moves the differences between the two tyres of each axle on by one step.

    Heat as in condition_kernel.heat_tyre, for the difference of a tyre from its axle: surroundings cancel out [P].
    """
    for c in range(len(v)):
        p, airflow = table[c], abs(v[c]) ** 0.8
        for i in range(2):
            uneven = 2 * share_left[c, i] - 1  # friction follows load, so the left tyre's share differs from half by this
            worn = wear[i][c]
            if active[c]:
                d_wear[c, i] += uneven * max(worn - wear_then[c, i], 0.0)
                slid, braked, driven_w = ((force[c, SLIDE_FRONT], force[c, BRAKE_FRONT_W], 0.0) if i == 0 else
                                          (force[c, SLIDE_REAR], force[c, BRAKE_REAR_W], force[c, ENGINE_W]))
                extra = (slid + ROLLING_SLIP * (braked + driven_w)) * uneven
                link = p.surface_core_conductance[i]
                out = (p.tyre_still_cooling[i] + airflow * p.tyre_air_cooling[i]
                       + p.tyre_road_conductance[i] * (1 + p.water_cooling * wetness[c]))
                a, b = p.surface_heat_capacity[i] / dt, p.core_heat_capacity[i] / dt
                surface_in = a * d_surface[c, i] + p.tyre_heat_share * extra
                core_in = b * d_core[c, i] + uneven * flexing(abs(v[c]), i, p)
                det = (a + link + out) * (b + link) - link**2
                d_surface[c, i] = (surface_in * (b + link) + link * core_in) / det
                d_core[c, i] = (core_in * (a + link + out) + link * surface_in) / det
            d_wear[c, i] = min(max(d_wear[c, i], -worn), worn)
            wear_then[c, i] = worn
        driven[c] = distance[c]


class Wheels(Effect):
    """Arrays per wheel are (n_cars, 4) in the order FL, FR, RL, RR; arrays per axle (n_cars, 2)."""

    def __init__(self, params: WheelParams = WheelParams()):
        self.params = params

    def bind(self, sim) -> None:
        car, n = sim.car, sim.n_cars
        self._sim = sim
        self._build = Build(np.array([car.cg_to_front, car.cg_to_front - car.wheelbase]), np.array([car.mu_front, car.mu_rear]),
                            car.mu_load, car.mass, car.cg_height, car.track_width, self.params.kerb_height, self.params.kerb_stiff)
        self.roll_front = np.full(n, self.params.roll_front)
        self.load = np.zeros((n, 4))            # N on each tyre
        self.strike = np.zeros((n, 4))          # N a kerb adds to a wheel now
        self.worst = np.zeros((n, 4))           # N, hardest strike since the car was placed
        self._rise, self._followed = np.zeros((n, 4)), np.zeros((n, 4))
        self._grip, self._ratio, self._factor = np.ones((n, 4)), np.ones((n, 2)), np.ones((n, 2))
        self.lean, self._edge, self._rolled = np.zeros((3, n, 2))  # see body_roll.py; `lean`: rad and rad/s, + to the right
        self.tilt = np.zeros((n, 2))            # N that uneven downforce puts on the right wheel of each axle (damage.py)
        p = self.params
        self._roll: Roll = roll_numbers(p.roll_stiffness, p.roll_inertia, p.roll_damping, p.kerb_climb, sim.dt)
        self._left = np.full((n, 2), 0.5)       # share of an axle's load on its left wheel
        # Left tyre minus the mean of its axle
        self._d_surface, self._d_core, self._d_wear = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
        self._wear_then, self._driven = np.zeros((n, 2)), np.zeros(n)

    def fit(self, c, roll_front: float) -> None:
        """Set-up of car(s) c; it lasts until it is changed."""
        _check_roll(roll_front)
        self.roll_front[c] = roll_front

    def renew(self, sim, c: int) -> None:
        self.strike[c] = self.worst[c] = self._rise[c] = self._followed[c] = 0.0
        self.lean[c] = self._edge[c] = self.tilt[c] = 0.0
        self._left[c] = 0.5
        self._equal(c)

    def _equal(self, c) -> None:
        self._d_surface[c] = self._d_core[c] = self._d_wear[c] = self._wear_then[c] = self._driven[c] = 0.0

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        grip, rise = (self._grip, self._rise) if sim.runoff is None else (sim.runoff.grip, sim.runoff.rise)
        load_wheels(self._factor, self.load, self._left, self.strike, self.worst, self._followed, grip, rise,
                    self.roll_front, sim.force, cond, 1 - math.exp(-sim.dt / self.params.settle_s), self._build, sim.plain,
                    sim.track_id, sim.near, sim.heading, sim.lateral, sim.left, sim.right, sim._theta, sim._kerb, sim._n,
                    sim._length, sim.runoff is not None, sim.n_cars >= kernel.PARALLEL_FROM,
                    self.params.body_roll, self.lean, self._edge, self._rolled, self.tilt, sim.v, self._roll)
        work_in(cond, self._factor, self._ratio if sim.condition is None else self._tyres(sim))
        if self.params.split_yaw:
            add_split_yaw(cond, grip, sim.force, sim.v, self._build)

    def _tyres(self, sim) -> np.ndarray:
        s = sim.condition.state
        tyre_ratio(self._ratio, self._left, self._d_surface, self._d_core, self._d_wear, self._wear_then, self._driven,
                   (s.surface_front, s.surface_rear), (s.core_front, s.core_rear), (s.wear_front, s.wear_rear),
                   (s.grain_front, s.grain_rear), s.compound, s.tyre_distance, sim.condition._table)
        return self._ratio

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        if sim.condition is None:
            return
        s = sim.condition.state
        use_tyres(self._d_surface, self._d_core, self._d_wear, self._wear_then, self._driven, self._left,
                  (s.wear_front, s.wear_rear), s.tyre_distance, sim.force, sim.v, sim.wearing.wetness, active,
                  sim.condition._table, sim.dt)

    # ---------------------------------------------------------------- what can be read

    def _per_wheel(self, name: str, difference: np.ndarray) -> np.ndarray:
        s = self._sim.condition.state
        front, rear = getattr(s, f"{name}_front"), getattr(s, f"{name}_rear")
        return np.column_stack([front + difference[:, 0], front - difference[:, 0],
                                rear + difference[:, 1], rear - difference[:, 1]])

    @property
    def surface(self) -> np.ndarray:
        """C, tread surface of each tyre."""
        return self._per_wheel("surface", self._d_surface)

    @property
    def core(self) -> np.ndarray:
        """C, inside of each tyre."""
        return self._per_wheel("core", self._d_core)

    @property
    def wear(self) -> np.ndarray:
        """0 new, 1 worn out."""
        return self._per_wheel("wear", self._d_wear)

    def channels(self) -> tuple:
        from .telemetry import CORNERS, Channel
        read = [("tyre_load", "kN", "load on the tyre", lambda: 1e-3 * self.load),
                ("kerb_strike", "kN", "load a kerb adds", lambda: 1e-3 * self.strike)]
        if self._sim.condition is not None:
            read += [("tyre_temp", "C", "surface temperature", lambda: self.surface),
                     ("tyre_core", "C", "temperature inside", lambda: self.core),
                     ("tyre_wear", "%", "tread used", lambda: 100 * np.maximum(self.wear, 0.0))]
        return (*(Channel(f"{kind}_{c}", "tyres", unit, f"{about}, {where}", lambda p, get=get, i=i: get()[:, i])
                  for kind, unit, about, get in read for i, (c, where) in enumerate(CORNERS.items())),
                Channel("roll_front", "set-up", "%", "share of the sideways weight transfer taken by the front axle",
                        lambda p: 100 * self.roll_front))
