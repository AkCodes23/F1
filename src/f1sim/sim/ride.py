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

import numpy as np
from numba import njit
from scipy.linalg import expm

from f1sim.car.dynamic import AIR_DENSITY, GRAVITY
from f1sim.track.road import KERB_WIDTH_M

from .dynamics import COND, DRS_PEDAL, FORCE
from .effects import Effect

# SUBSTEPS, SLOW and SETTLE_ROUNDS are numerical choices, not properties of a car.
SUBSTEPS = 10     # per control step: 5 ms, against about 90 ms for the fastest bounce
SLOW = 10.0       # m/s, below this the parts of `cond` that count per unit of air pressure fade out
SETTLE_ROUNDS = 40
SETUP = ("static_front", "static_rear", "stiff_front", "stiff_rear")  # what a team changes between sessions
SWITCHES = ("roll", "kerbs", "porpoising")
# Road roughness: waves of these lengths, sizes in proportion to length as in ISO 8608 (waviness 2) [R].
WAVE_M = np.array([23.0, 11.0, 6.0])          # [E]
WAVE_START = np.array([0.3, 2.1, 4.4])        # rad, arbitrary but fixed, so that every lap is the same
WAVE_SIZE = WAVE_M * np.sqrt(2 / np.sum(WAVE_M**2))  # rms of the sum is 1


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
    kerb_height: float = 0.03        # m at the outer edge; rises evenly from the white line [E]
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


@njit(cache=True)
def road_bump(place, lap, size):
    """Height of the road's bumps. Whole waves per lap, so that the start line is no step."""
    total = 0.0
    for k in range(len(WAVE_M)):
        turns = max(np.floor(lap / WAVE_M[k] + 0.5), 1.0)
        total += WAVE_SIZE[k] * np.sin(2 * np.pi * turns * place / lap + WAVE_START[k])
    return size * total


@njit(cache=True)
def kerb_rise(rise, track_id, near, heading, lateral, left, right, n, length, theta, kerb, arms, half, size):
    """Fills `rise`: m the kerb lifts each axle, the mean of its left and right wheels."""
    for c in range(len(near)):
        t = track_id[c]
        angle = heading[c] - theta[t, near[c]]
        along, across = np.cos(angle), np.sin(angle)
        for i in range(2):
            rise[c, i] = 0.0
            station = (near[c] + int(np.floor(arms[i] * along * n[t] / length[t] + 0.5))) % n[t]
            if not kerb[t, station]:
                continue
            for side in (-half, half):
                place = lateral[c] + arms[i] * across + side * along
                beyond = max(place - left[c], -place - right[c]) / KERB_WIDTH_M
                if 0 < beyond <= 1:
                    rise[c, i] += 0.5 * size * beyond


@njit(cache=True)
def bounce(body, flow, kerb, mean, push, down, kerb_under, seal, speed, s, lap, motion, stiff, damp, static, best,
           gain, share, sharpness, flow_lag, climb, plank, plank_stiff, roughness, arms, h, substeps):
    """Move every car's body on by one control step. Updates body, flow and kerb; fills `mean`.

    body: rise above the height at rest, front and rear, then the speeds of both. mean: lift factors, load on the
    tyres above that at rest, load on the plank; each front and rear, averaged over the step.

    Springs, dampers and inertia are solved exactly (`motion`), so they are stable for any set-up. The downforce is
    limited, so it can only push the body so far. The plank is the one stiff force left outside; it acts on the
    height a substep ahead, which is stable while plank_stiff h^2 / mass < 2 (Ride._solve_motion checks it).
    """
    off, rest, under, rising, before = np.zeros(4), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2)
    for c in range(len(body)):
        keep, felt = 0.0, 0.0  # share of the old flow left after a substep, and on average during it
        if flow_lag > 0:
            late = max(speed[c], 1e-3) * h / flow_lag
            keep = np.exp(-late)
            felt = (1 - keep) / late
        keep_kerb = np.exp(-speed[c] * h / climb)
        for j in range(6):
            mean[c, j] = 0.0
        for i in range(2):
            before[i] = road_bump(s[c] + arms[i], lap[c], roughness) if roughness > 0 else 0.0
        for k in range(substeps):
            for i in range(2):
                height, pace = static[i] + body[c, i], body[c, i + 2]
                bump = 0.0
                if roughness > 0:
                    bump = road_bump(s[c] + arms[i] + speed[c] * h * (k + 1), lap[c], roughness)
                old = kerb[c, i]
                kerb[c, i] = kerb_under[c, i] + (old - kerb_under[c, i]) * keep_kerb
                under[i] = kerb[c, i] + bump
                rising[i] = (under[i] - old - before[i]) / h
                # The floor is over the road, not over the kerb. Height in the middle of the substep: no false lag.
                wanted = seal[c] * floor_flow(height + pace * h / 2 - (bump + before[i]) / 2, best[i], sharpness)
                lift = 1 - share + share * gain[i] * (wanted + (flow[c, i] - wanted) * felt)
                flow[c, i] = wanted + (flow[c, i] - wanted) * keep
                contact = plank_stiff * max(plank - (height + pace * h - bump), 0.0)
                load = push[c, i] + down[c, i] * lift - contact
                rest[i] = (old + before[i] + under[i]) / 2 + (damp[i] * rising[i] - load) / stiff[i]
                before[i] = bump
                mean[c, i] += lift
                mean[c, i + 4] += contact
            for i in range(2):
                off[i], off[i + 2] = body[c, i] - rest[i], body[c, i + 2]
            for i in range(4):
                total = rest[i] if i < 2 else 0.0
                for j in range(4):
                    total += motion[i, j] * off[j]
                body[c, i] = total
            for i in range(2):
                mean[c, i + 2] += stiff[i] * (under[i] - body[c, i]) + damp[i] * (rising[i] - body[c, i + 2])
        for j in range(6):
            mean[c, j] /= substeps


class Ride(Effect):
    """All arrays are (n_cars, 2): front, rear, unless said otherwise."""

    def __init__(self, params: RideParams = STANDARD):
        self.params = p = params
        self._static = np.array([p.static_front, p.static_rear])
        self._stiff = np.array([p.stiff_front, p.stiff_rear])
        self._damp = np.array([p.damp_front, p.damp_rear])
        self._best = np.array([p.best_front, p.best_rear])
        self._lag = p.flow_lag if p.porpoising else 0.0

    def bind(self, sim) -> None:
        car, n = sim.car, sim.n_cars
        self._arms = np.array([car.cg_to_front, car.cg_to_front - car.wheelbase])  # m ahead of the centre of mass
        self._weight_share = np.array([-self._arms[1], self._arms[0]]) / car.wheelbase
        self._aero_share = np.array([car.aero_front, 1 - car.aero_front])
        self._rest = car.mass * GRAVITY * self._weight_share  # N on the axles at which the static heights hold
        self._motion = self._solve_motion(car, sim.dt / SUBSTEPS)
        self._gain = self._reference_gain(car)
        self.body = np.zeros((n, 4))            # m and m/s, see `bounce`
        self.flow = np.ones((n, 2))             # what the floor does now, 1 at its best
        self.kerb = np.zeros((n, 2))            # m the wheels of an axle stand higher, mean of left and right
        self.roll = np.zeros(n)                 # rad, + leaning to the right (turning left)
        self.lift = np.ones((n, 2))             # downforce factors, mean over the last step
        self.touching = np.zeros((n, 2))        # N carried by the plank instead of the tyres
        self._split = np.tile(self._aero_share, (n, 1))  # downforce per axle at lift 1, over pressure and area
        self._kerb_under, self._mean = np.zeros((n, 2)), np.zeros((n, 6))

    def renew(self, sim, c: int) -> None:
        """Settled for its speed, as if the car had been driving steadily."""
        down = 0.5 * AIR_DENSITY * (sim.v[c] ** 2 + sim.vy[c] ** 2) * sim.car.lift_area * self._aero_share
        push = sim.mass[c] * GRAVITY * self._weight_share - self._rest
        height = self._settled(push, down)
        self.body[c, :2], self.body[c, 2:] = height - self._static, 0.0
        self.flow[c] = self._flow(height)
        self.kerb[c] = self.roll[c] = self.touching[c] = 0.0
        self.lift[c], self._split[c] = self._factor(self.flow[c]), self._aero_share

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        p, car, h = self.params, sim.car, sim.dt / SUBSTEPS
        speed = np.hypot(sim.v, sim.vy)
        press = 0.5 * AIR_DENSITY * speed**2
        open_flap = sim.drs_allowed & sim._drs[sim.track_id, sim.near] & (actions[:, 1] > DRS_PEDAL)  # as drive_car does
        flap = np.where(open_flap, car.drs_rear_lift, 1.0)
        self._split[:, 0] = self._aero_share[0] * cond[:, COND["lift_front"]]
        self._split[:, 1] = self._aero_share[1] * cond[:, COND["lift_rear"]] * flap
        down = (press * car.lift_area)[:, None] * self._split
        mass = car.mass + cond[:, COND["extra_mass"]]
        push = self._push(sim, cond, mass)
        if p.kerbs and not sim.plain:
            kerb_rise(self._kerb_under, sim.track_id, sim.near, sim.heading, sim.lateral, sim.left, sim.right, sim._n,
                      sim._length, sim._theta, sim._kerb, self._arms, 0.5 * car.track_width, p.kerb_height)
        bounce(self.body, self.flow, self.kerb, self._mean, push, down, self._kerb_under, self._seal(sim, cond, mass),
               speed, sim.s, sim._length[sim.track_id], self._motion, self._stiff, self._damp, self._static, self._best,
               self._gain, p.floor_share, p.stall_sharpness, self._lag, p.kerb_climb, p.plank, p.plank_stiff,
               p.roughness, self._arms, h, SUBSTEPS)
        self.lift, self.touching = self._mean[:, :2].copy(), self._mean[:, 4:].copy()
        self._work_in(car, cond, mass, press, open_flap, flap, self._mean[:, 2:4] - push - down * self.lift)

    def _work_in(self, car, cond, mass, press, open_flap, flap, extra) -> None:
        """Lift, drag and the load `extra` (N per axle, above what the car has when nothing moves) into `cond`."""
        firm = np.maximum(press, 0.5 * AIR_DENSITY * SLOW**2)
        total = extra[:, 0] + extra[:, 1]
        # `heave` loads the axles as weight does; what is left of `extra` goes from the rear axle to the front one.
        moved = (extra[:, 0] - total * self._weight_share[0]) / (firm * car.lift_area)
        cond[:, COND["heave"]] += total / mass
        front, rear = COND["lift_front"], COND["lift_rear"]
        cond[:, front] = cond[:, front] * self.lift[:, 0] + moved / self._aero_share[0]
        cond[:, rear] = cond[:, rear] * self.lift[:, 1] - moved / (self._aero_share[1] * flap)
        scrape = self.params.plank_friction * (self.touching[:, 0] + self.touching[:, 1])
        cond[:, COND["drag"]] += scrape / (firm * car.drag_area * np.where(open_flap, car.drs_drag, 1.0))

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
        from .telemetry import Channel
        rake = lambda p: (self.height[:, 1] - self.height[:, 0]) / p.sim.car.wheelbase
        return (
            Channel("ride_height_front", "chassis", "mm", "floor to road, front axle", lambda p: 1e3 * self.height[:, 0]),
            Channel("ride_height_rear", "chassis", "mm", "floor to road, rear axle", lambda p: 1e3 * self.height[:, 1]),
            Channel("pitch", "chassis", "deg", "floor against road, + nose down; includes the rake of the set-up",
                    lambda p: np.degrees(rake(p))),
            Channel("roll", "chassis", "deg", "+ leaning to the right, as when turning left", lambda p: np.degrees(self.roll)),
            Channel("aero_balance", "aero", "%", "share of the downforce on the front axle", lambda p: 100 * self.balance),
            Channel("plank_load", "chassis", "kN", "carried by the plank on the road", lambda p: 1e-3 * self.touching.sum(axis=1)),
        )

    # ---------------------------------------------------------------- what acts on the body

    def _push(self, sim, cond, mass) -> np.ndarray:
        """N per axle above the load at rest, without downforce. Same sums as dynamics.substep [P]."""
        car = sim.car
        level = GRAVITY * np.cos(cond[:, COND["slope"]]) * np.cos(cond[:, COND["bank"]])
        weight = mass * np.maximum(level + cond[:, COND["heave"]], 0.0)
        shift = mass * sim.force[:, FORCE["ax"]] * (car.cg_height / car.wheelbase)
        return np.column_stack([weight * self._weight_share[0] - shift - self._rest[0],
                                weight * self._weight_share[1] + shift - self._rest[1]])

    def _seal(self, sim, cond, mass) -> np.ndarray:
        """Share of the floor's work left when its inner edge rises. The lean is the steady one for the cornering force."""
        if not self.params.roll:
            return np.ones(sim.n_cars)
        sideways = sim.force[:, FORCE["ay"]] + GRAVITY * np.sin(cond[:, COND["bank"]])
        self.roll = mass * sideways * (sim.car.cg_height / self.params.roll_stiffness)
        return 1 / (1 + (self.params.floor_half_width / self.params.roll_seal * self.roll) ** 2)

    # ---------------------------------------------------------------- worked out once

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
        return 1 / self._flow(np.array([p.static_front, p.static_rear]) - down / np.array([p.stiff_front, p.stiff_rear]))

    def _flow(self, height) -> np.ndarray:
        return np.array([floor_flow(h, best, self.params.stall_sharpness) for h, best in zip(height, self._best)])

    def _factor(self, flow) -> np.ndarray:
        return 1 - self.params.floor_share + self.params.floor_share * self._gain * flow

    def _settled(self, push, down) -> np.ndarray:
        """Heights at which springs, weight and downforce are in balance (a car that is too low rests on its plank)."""
        height = self._static - (push + down) / self._stiff
        for _ in range(SETTLE_ROUNDS):  # half steps: the balance may lie on the steep, stalling side
            wanted = self._static - (push + down * self._factor(self._flow(height))) / self._stiff
            height = np.maximum(0.5 * (height + wanted), self.params.plank)
        return height
