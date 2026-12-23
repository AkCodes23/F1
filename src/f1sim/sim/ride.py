"""Suspension and ground effect of the dynamic car: BatchSim(..., effects=[..., Ride()]).

The body stands on one spring and damper per axle. Weight, downforce, weight transfer, dips, kerbs and the plank
push it up and down. The floor makes most downforce at one best height: less above it (it leaks), and quickly less
below it (it stalls). So braking, which lowers the nose and lifts the rear, moves downforce to the front axle.

Porpoising (RideParams.porpoising, off by default: teams had largely removed it by 2023) is not put in, it follows
once the flow under the floor needs time to answer a change of height. On the stalling side the late answer pushes in
the direction the car is already moving. Once that outweighs the dampers the bouncing grows, until the car leaves
the stall or hits the road.

What the rest of the car feels, through `cond`: downforce per axle, plank friction as drag, and the difference between
what the tyres carry while the body moves and what they would carry at rest (`heave` for the sum of both axles, the
lift factors for the part that goes from one axle to the other; that part fades out below SLOW).

The lift factors are 1 at a steady 55 m/s on a straight with the standard set-up, because DynamicCar's downforce is
an average from real laps. A different set-up is compared with that standard car, so lowering it can gain or lose.

Give Ride last in `effects`: it needs the air and the mass that the others have set.

What two axles cannot show: roll only lets the floor leak, it loads no outer wheel; a kerb under one side lifts the
whole axle by half and turns nothing. Also left out: wheels that hop or leave the road (their load just ends at
nothing), ridges on kerbs, anti-dive geometry, and the effect of fuel on how fast the body moves (its weight does count).

[R] published, [P] physics, [E] estimate. Teams keep all of this secret: nearly every number is an estimate, chosen so
that heights stay plausible from 0 to 340 km/h. None is fitted or measured.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import NamedTuple

import numpy as np
from numba import njit, prange
from scipy.linalg import expm

from f1sim.car.dynamic import AIR_DENSITY, GRAVITY, DynamicCar
from f1sim.track.road import KERB_WIDTH_M

from . import kernel
from .dynamics import COND, DRS_PEDAL, FORCE
from .effects import Effect
from .road_bumps import bump_at, bump_table, road_bump  # noqa: F401  road_bump is used from here

SUBSTEPS = 10     # numerical choices, like the next two; per control step: 5 ms, against about 90 ms for the fastest bounce
SLOW = 10.0       # m/s, below this the parts of `cond` that count per unit of air pressure fade out
SETTLE_ROUNDS = 40
BLOCK = 16        # cars that one thread takes at a time
EXTRA_MASS, SLOPE, BANK, HEAVE, DRAG = (COND[name] for name in ("extra_mass", "slope", "bank", "heave", "drag"))
LIFT_FRONT, LIFT_REAR, AX, AY = COND["lift_front"], COND["lift_rear"], FORCE["ax"], FORCE["ay"]
NO_RISE = np.zeros((0, 4))  # the kerbs of track/road.py, all alike, instead of those of track/kerbs.py
SETUP = ("static_front", "static_rear", "stiff_front", "stiff_rear")  # what a team changes between sessions
SWITCHES = ("roll", "kerbs", "porpoising")


@dataclass(frozen=True)
class RideParams:
    # Set-up
    static_front: float = 0.034      # m, floor to road at rest [E]
    static_rear: float = 0.060       # m [E]
    stiff_front: float = 900e3       # N/m, springs and tyres of the whole axle together [E]
    stiff_rear: float = 600e3        # N/m [E]
    # Switches
    roll: bool = True                # the floor leaks when the car leans
    kerbs: bool = True               # kerbs lift the axles
    porpoising: bool = False         # the flow answers late, see flow_lag
    # Body
    damp_front: float = 4e3          # N s/m, whole axle; low, because the tyres do much of the springing [E]
    damp_rear: float = 4e3           # N s/m [E]
    pitch_inertia: float = 1100.0    # kg m^2, as DynamicCar.yaw_inertia [E]
    roll_stiffness: float = 1.2e6    # N m/rad, about 0.45 degrees at 4 g [E]
    # Floor
    best_front: float = 0.018        # m, height at which the front makes most downforce [E]
    best_rear: float = 0.028         # m [E]
    floor_share: float = 0.6         # share of each axle's downforce that depends on its height [E]
    stall_sharpness: float = 3.0     # 1: lost as slowly below the best height as above it [E]
    flow_lag: float = 2.0            # m the car travels while the flow adapts; only with porpoising [E]
    floor_half_width: float = 0.70   # m, from the middle to the sealing edge [E]
    roll_seal: float = 0.038         # m, rise of that edge at which half of the floor's work is lost [E]
    # Road contact
    plank: float = 0.006             # m, height at which the plank touches the road [E]
    plank_stiff: float = 4e6         # N/m [E]
    plank_friction: float = 0.3      # [E]
    kerb_height: float = 0.03        # m at the outer edge; rises evenly from the white line [E]. With RunOff: 0 is off, no more
    kerb_climb: float = 1.0          # m travelled while a wheel climbs or drops most of the way [E]
    roughness: float = 0.0           # m rms, bumps of the road; 0 is off, 0.001 to 0.002 is a bumpy circuit [E]
    reference_speed: float = 55.0    # m/s, steady state in which the lift factors are 1

    def __post_init__(self):
        may_be_zero = ("flow_lag", "plank", "plank_friction", "kerb_height", "roughness", "floor_share")
        for name in (f.name for f in fields(self) if f.name not in SWITCHES):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0 or (value == 0 and name not in may_be_zero):
                raise ValueError(f"{name} must be {'at least' if name in may_be_zero else 'above'} zero")
        if self.floor_share >= 1:
            raise ValueError("floor_share must be below 1")
        if self.stall_sharpness < 1:
            raise ValueError("stall_sharpness must be at least 1")
        if min(self.static_front, self.static_rear) <= self.plank:
            raise ValueError("the car must stand clear of the road")


STANDARD = RideParams()


@njit(cache=True)
def floor_flow(height, best, sharpness):
    """1 at the best height, less above it (the floor leaks) and below it (the flow stalls)."""
    r = max(height, 1e-4) / best
    if r < 1.0:
        r = r**sharpness
    return 2 * r / (1 + r * r)


class Build(NamedTuple):
    """Numbers of the car and its set-up for the compiled functions, made in Ride._numbers; arrays are front, rear."""
    arms: np.ndarray           # m ahead of the centre of mass
    weight_share: np.ndarray
    aero_share: np.ndarray
    rest: np.ndarray           # N on the axles at which the static heights hold
    motion: np.ndarray         # see Ride._solve_motion
    stiff: np.ndarray
    damp: np.ndarray
    static: np.ndarray
    best: np.ndarray
    gain: np.ndarray
    half_track: float
    shift: float               # height of the centre of mass over the wheelbase
    lean: float                # rad of roll per N sideways, 0 when roll is switched off
    leak: float                # 1/rad, see `seal` in ride_cars
    kerb_height: float         # 0 without kerbs
    lag: float                 # the rest as in DynamicCar and RideParams
    mass: float
    lift_area: float
    drag_area: float
    drs_rear_lift: float
    drs_drag: float
    floor_share: float
    stall_sharpness: float
    kerb_climb: float
    plank: float
    plank_stiff: float
    plank_friction: float
    bumps: np.ndarray          # m, a row per circuit (road_bumps.py)
    bumpy: np.ndarray          # whether the circuit has any


@njit(cache=True)
def kerb_rise(c, rise, track_id, near, heading, lateral, left, right, n, length, theta, kerb, b):
    """Fills `rise`: m the kerb lifts each axle, the mean of its left and right wheels."""
    t = track_id[c]
    angle = heading[c] - theta[t, near[c]]
    along, across = np.cos(angle), np.sin(angle)
    for i in range(2):
        rise[i] = 0.0
        station = (near[c] + int(np.floor(b.arms[i] * along * n[t] / length[t] + 0.5))) % n[t]
        if not kerb[t, station]:
            continue
        for side in (-b.half_track, b.half_track):
            place = lateral[c] + b.arms[i] * across + side * along
            beyond = max(place - left[c], -place - right[c]) / KERB_WIDTH_M
            if 0 < beyond <= 1:
                rise[i] += 0.5 * b.kerb_height * beyond


@njit(cache=True)
def bounce(body, flow, kerb, mean, push, down, kerb_under, seal, speed, s, lap, road, bumpy, h, b, room):
    """Move one car's body on by one control step. Updates body, flow and kerb; fills `mean`.
    body: rise above the height at rest, front and rear, then the speeds of both. mean: lift factors, load on the
    tyres above that at rest, load on the plank; each front and rear, averaged over the step. room: work space.

    Springs, dampers and inertia are solved exactly (`motion`), so they are stable for any set-up. The downforce is limited, so
    it can only push the body so far. The plank is the one stiff force left outside; it acts on the height a substep ahead,
    which is stable while plank_stiff h^2 / mass < 2 (Ride._solve_motion checks it).
    """
    off, rest, under, rising, before = room
    keep, felt = 0.0, 0.0  # share of the old flow left after a substep, and on average during it
    if b.lag > 0:
        late = max(speed, 1e-3) * h / b.lag
        keep = np.exp(-late)
        felt = (1 - keep) / late
    keep_kerb = np.exp(-speed * h / b.kerb_climb)
    mean[:] = 0.0
    for i in range(2):
        before[i] = bump_at(road, s + b.arms[i], lap) if bumpy else 0.0
    for k in range(SUBSTEPS):
        for i in range(2):
            height, pace = b.static[i] + body[i], body[i + 2]
            bump = 0.0
            if bumpy:
                bump = bump_at(road, s + b.arms[i] + speed * h * (k + 1), lap)
            old = kerb[i]
            kerb[i] = kerb_under[i] + (old - kerb_under[i]) * keep_kerb
            under[i] = kerb[i] + bump
            rising[i] = (under[i] - old - before[i]) / h
            # The floor is over the road, not over the kerb. Height in the middle of the substep: no false lag.
            wanted = seal * floor_flow(height + pace * h / 2 - (bump + before[i]) / 2, b.best[i], b.stall_sharpness)
            lift = 1 - b.floor_share + b.floor_share * b.gain[i] * (wanted + (flow[i] - wanted) * felt)
            flow[i] = wanted + (flow[i] - wanted) * keep
            contact = b.plank_stiff * max(b.plank - (height + pace * h - bump), 0.0)
            load = push[i] + down[i] * lift - contact
            rest[i] = (old + before[i] + under[i]) / 2 + (b.damp[i] * rising[i] - load) / b.stiff[i]
            before[i] = bump
            mean[i] += lift
            mean[i + 4] += contact
        for i in range(2):
            off[i], off[i + 2] = body[i] - rest[i], body[i + 2]
        for i in range(4):
            total = rest[i] if i < 2 else 0.0
            for j in range(4):
                total += b.motion[i, j] * off[j]
            body[i] = total
        for i in range(2):
            mean[i + 2] += b.stiff[i] * (under[i] - body[i]) + b.damp[i] * (rising[i] - body[i + 2])
    mean /= SUBSTEPS


@njit(cache=True)
def ride_cars(first, last, cond, body, flow, kerb, roll, mean, split, h, b, v, vy, s, force, actions, drs_allowed, drs_zone,
              track_id, near, heading, lateral, left, right, n, length, theta, kerb_at, rise):
    """One control step of the cars from `first` up to `last`: what acts on the body, its motion, what the car feels."""
    push, down, under, room = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros((5, 4))
    for c in range(first, last):
        speed = np.hypot(v[c], vy[c])
        press = 0.5 * AIR_DENSITY * speed**2
        open_flap = drs_allowed[c] and drs_zone[track_id[c], near[c]] and actions[c, 1] > DRS_PEDAL  # as drive_car does
        flap = b.drs_rear_lift if open_flap else 1.0
        split[c, 0] = b.aero_share[0] * cond[c, LIFT_FRONT]
        split[c, 1] = b.aero_share[1] * cond[c, LIFT_REAR] * flap
        # N per axle above the load at rest, without downforce. Same sums as dynamics.substep [P].
        mass = b.mass + cond[c, EXTRA_MASS]
        weight = mass * max(GRAVITY * np.cos(cond[c, SLOPE]) * np.cos(cond[c, BANK]) + cond[c, HEAVE], 0.0)
        shift = mass * force[c, AX] * b.shift
        push[0] = weight * b.weight_share[0] - shift - b.rest[0]
        push[1] = weight * b.weight_share[1] + shift - b.rest[1]
        for i in range(2):
            down[i] = press * b.lift_area * split[c, i]
        # Share of the floor's work left when its inner edge rises. The lean is the steady one for the cornering force.
        roll[c] = mass * (force[c, AY] + GRAVITY * np.sin(cond[c, BANK])) * b.lean
        seal = 1 / (1 + (b.leak * roll[c]) ** 2)
        if b.kerb_height > 0 and len(rise):  # sim/runoff.py has looked under every wheel
            under[0], under[1] = 0.5 * (rise[c, 0] + rise[c, 1]), 0.5 * (rise[c, 2] + rise[c, 3])
        elif b.kerb_height > 0:
            kerb_rise(c, under, track_id, near, heading, lateral, left, right, n, length, theta, kerb_at, b)
        felt = mean[c]
        k = track_id[c]
        bounce(body[c], flow[c], kerb[c], felt, push, down, under, seal, speed, s[c], length[k], b.bumps[k], b.bumpy[k], h, b, room)

        # Into `cond`. `heave` loads the axles as weight does; the rest of `extra` goes from the rear axle to the front.
        extra = felt[2] - push[0] - down[0] * felt[0]
        total = extra + (felt[3] - push[1] - down[1] * felt[1])
        firm = max(press, 0.5 * AIR_DENSITY * SLOW**2)
        moved = (extra - total * b.weight_share[0]) / (firm * b.lift_area)
        cond[c, HEAVE] += total / mass
        cond[c, LIFT_FRONT] = cond[c, LIFT_FRONT] * felt[0] + moved / b.aero_share[0]
        cond[c, LIFT_REAR] = cond[c, LIFT_REAR] * felt[1] - moved / (b.aero_share[1] * flap)
        cond[c, DRAG] += b.plank_friction * (felt[4] + felt[5]) / (firm * b.drag_area * (b.drs_drag if open_flap else 1.0))


@njit(cache=True, parallel=True)
def ride_all(many, cond, body, flow, kerb, roll, mean, split, h, b, v, vy, s, force, actions, drs_allowed, drs_zone,
             track_id, near, heading, lateral, left, right, n, length, theta, kerb_at, rise):
    if many:
        for k in prange((len(cond) + BLOCK - 1) // BLOCK):
            ride_cars(k * BLOCK, min((k + 1) * BLOCK, len(cond)), cond, body, flow, kerb, roll, mean, split, h, b, v, vy, s,
                      force, actions, drs_allowed, drs_zone, track_id, near, heading, lateral, left, right, n, length, theta,
                      kerb_at, rise)
    else:
        ride_cars(0, len(cond), cond, body, flow, kerb, roll, mean, split, h, b, v, vy, s, force, actions, drs_allowed,
                  drs_zone, track_id, near, heading, lateral, left, right, n, length, theta, kerb_at, rise)


@njit(cache=True)
def settled(push, down, static, stiff, best, gain, share, sharpness, plank):
    """Heights at which springs, weight and downforce are in balance (a car that is too low rests on its plank)."""
    height = static - (push + down) / stiff
    for _ in range(SETTLE_ROUNDS):  # half steps: the balance may lie on the steep, stalling side
        for i in range(2):
            lift = 1 - share + share * gain[i] * floor_flow(height[i], best[i], sharpness)
            wanted = static[i] - (push[i] + down[i] * lift) / stiff[i]
            height[i] = max(0.5 * (height[i] + wanted), plank)
    return height


class Ride(Effect):
    """All arrays are (n_cars, 2): front, rear, unless said otherwise."""

    def __init__(self, params: RideParams = STANDARD, bumps=None, places=None):
        """`bumps`: gives the roughness of a circuit by its name, in place of the one in `params`.
        `places`: the same for the places where it is rougher, see bump_table."""
        self.params, self._bumps, self._places = (p := params), bumps, places
        self._static = np.array([p.static_front, p.static_rear])
        self._best = np.array([p.best_front, p.best_rear])
        self._lag = p.flow_lag if p.porpoising else 0.0

    def bind(self, sim) -> None:
        car, n = sim.car, sim.n_cars
        self._arms = np.array([car.cg_to_front, car.cg_to_front - car.wheelbase])  # m ahead of the centre of mass
        self._weight_share = np.array([-self._arms[1], self._arms[0]]) / car.wheelbase
        self._aero_share = np.array([car.aero_front, 1 - car.aero_front])
        # The springs above are for the downforce of "f1-2025". A team with more of it fits stiffer ones, to ride as high [E]
        firm = car.lift_area / DynamicCar.lift_area
        self._stiff = firm * np.array([self.params.stiff_front, self.params.stiff_rear])
        self._damp = np.sqrt(firm) * np.array([self.params.damp_front, self.params.damp_rear])
        self._usual_stiff = firm * np.array([STANDARD.stiff_front, STANDARD.stiff_rear])
        self._rest = car.mass * GRAVITY * self._weight_share  # N on the axles at which the static heights hold
        self._motion = self._solve_motion(car, sim.dt / SUBSTEPS)
        self._gain = self._reference_gain(car)
        self.body = np.zeros((n, 4))            # m and m/s, see `bounce`
        self.flow = np.ones((n, 2))             # what the floor does now, 1 at its best
        self.kerb = np.zeros((n, 2))            # m the wheels of an axle stand higher, mean of left and right
        self.roll = np.zeros(n)                 # rad, + leaning to the right (turning left)
        self._mean = np.zeros((n, 6))           # over the last step, see `bounce`
        self.lift, self.touching = self._mean[:, :2], self._mean[:, 4:]  # downforce factors; N carried by the plank, not the tyres
        self.lift[:] = 1.0
        self._split = np.tile(self._aero_share, (n, 1))  # downforce per axle at lift 1, over pressure and area
        self._build = self._numbers(sim)

    def renew(self, sim, c: int) -> None:
        """Settled for its speed, as if the car had been driving steadily."""
        down = 0.5 * AIR_DENSITY * (sim.v[c] ** 2 + sim.vy[c] ** 2) * sim.car.lift_area * self._aero_share
        push = sim.mass[c] * GRAVITY * self._weight_share - self._rest
        height = settled(push, down, self._static, self._stiff, self._best, self._gain, self.params.floor_share,
                         self.params.stall_sharpness, self.params.plank)
        self.body[c, :2], self.body[c, 2:] = height - self._static, 0.0
        self.flow[c] = self._flow(height)
        self.kerb[c] = self.roll[c] = self.touching[c] = 0.0
        self.lift[c], self._split[c] = self._factor(self.flow[c]), self._aero_share

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        ride_all(sim.n_cars >= kernel.PARALLEL_FROM, cond, self.body, self.flow, self.kerb, self.roll, self._mean, self._split,
                 sim.dt / SUBSTEPS, self._build, sim.v, sim.vy, sim.s, sim.force, actions, sim.drs_allowed, sim._drs,
                 sim.track_id, sim.near, sim.heading, sim.lateral, sim.left, sim.right, sim._n, sim._length, sim._theta,
                 sim._kerb, NO_RISE if sim.runoff is None else sim.runoff.rise)

    @property
    def height(self) -> np.ndarray:
        """m from floor to road at each axle, without the road's bumps."""
        return self._static + self.body[:, :2]

    @property
    def balance(self) -> np.ndarray:
        """Share of the downforce on the front axle."""
        made = self._split * self.lift
        return made[:, 0] / np.maximum(made.sum(axis=1), 1e-9)  # a strong tailwind can leave none

    def channels(self) -> tuple:
        from .telemetry import Channel, enough_air
        rake = lambda p: (self.height[:, 1] - self.height[:, 0]) / p.sim.car.wheelbase
        return (
            Channel("ride_height_front", "chassis", "mm", "floor to road, front axle", lambda p: 1e3 * self.height[:, 0]),
            Channel("ride_height_rear", "chassis", "mm", "floor to road, rear axle", lambda p: 1e3 * self.height[:, 1]),
            Channel("pitch", "chassis", "deg", "floor against road, + nose down; includes the rake of the set-up",
                    lambda p: np.degrees(rake(p))),
            Channel("roll", "chassis", "deg", "+ leaning to the right, as when turning left", lambda p: np.degrees(self.roll)),
            Channel("aero_balance", "aero", "%", "share of the downforce on the front axle",
                    lambda p: enough_air(p, 100 * self.balance)),
            Channel("plank_load", "chassis", "kN", "carried by the plank on the road", lambda p: 1e-3 * self.touching.sum(axis=1)),
        )

    # ---------------------------------------------------------------- worked out once

    def _numbers(self, sim) -> Build:
        p, car = self.params, sim.car
        same = {name: getattr(owner, name) for owner in (car, p) for name in Build._fields if hasattr(owner, name)}
        sizes = np.array([self._bumps(k) if self._bumps else p.roughness for k in sim.names], dtype=float)
        return Build(**same | dict(
            arms=self._arms, weight_share=self._weight_share, aero_share=self._aero_share, rest=self._rest, motion=self._motion,
            stiff=self._stiff, damp=self._damp, static=self._static, best=self._best, gain=self._gain,
            half_track=0.5 * car.track_width, shift=car.cg_height / car.wheelbase,
            lean=car.cg_height / p.roll_stiffness if p.roll else 0.0, leak=p.floor_half_width / p.roll_seal,
            kerb_height=p.kerb_height if p.kerbs and not sim.plain else 0.0, lag=self._lag,
            bumps=bump_table(sim._length, sizes, [self._places(k) for k in sim.names] if self._places else None), bumpy=sizes > 0))

    def _solve_motion(self, car, h: float) -> np.ndarray:
        """Exact change of (rise, speed) over h for a body on its springs, heave and pitch together [P]."""
        p = self.params
        easy = 1 / car.mass + np.outer(self._arms, self._arms) / p.pitch_inertia  # acceleration at one axle per N at another
        if p.plank_stiff * h * h * np.linalg.eigvalsh(easy)[-1] > 1:
            raise ValueError("plank_stiff is too high for the time step")
        rates = np.zeros((4, 4))
        rates[:2, 2:] = np.eye(2)
        rates[2:, :2], rates[2:, 2:] = -easy * self._stiff, -easy * self._damp
        return np.ascontiguousarray(expm(rates * h))

    def _reference_gain(self, car) -> np.ndarray:
        """Makes the lift factors 1 for the standard set-up at the reference speed."""
        p = replace(self.params, **{name: getattr(STANDARD, name) for name in SETUP})
        down = 0.5 * AIR_DENSITY * p.reference_speed**2 * car.lift_area * self._aero_share
        return 1 / self._flow(np.array([p.static_front, p.static_rear]) - down / self._usual_stiff)

    def _flow(self, height) -> np.ndarray:
        return np.array([floor_flow(h, best, self.params.stall_sharpness) for h, best in zip(height, self._best)])

    def _factor(self, flow) -> np.ndarray:
        return 1 - self.params.floor_share + self.params.floor_share * self._gain * flow
