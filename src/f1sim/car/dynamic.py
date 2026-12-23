"""Parameters of the dynamic car and the performance limits that follow from them.

Two axles instead of four wheels: left and right tyres are lumped, but sideways weight transfer still
costs grip because a tyre gains less grip than load. The motion itself is in f1sim/sim/dynamics.py.

Where the numbers come from: [R] 2022-2025 technical rules, [M] measured from real laps in
data/reference, [T] TUMFTM laptime-simulation, F1 parameter file, [F] fitted by tools/fit_car.py to real laps,
[E] estimate. Real F1 tyre data is not public.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property

import numpy as np

GRAVITY = 9.81
AIR_DENSITY = 1.2            # kg/m^3 at about 20 C near sea level
LOAD_REFERENCE = 3000.0      # N per tyre at which the friction numbers hold [T]
COMBINED_CAP = 0.95          # most of an axle's grip that driving or braking hard uses up; leaves some to steer with
MIN_AXLE_LOAD = 200.0        # N, keeps a car with a light axle well defined
TABLE_TOP = 130              # m/s, last speed in the limit tables


@dataclass(frozen=True)
class DynamicCar:
    # Field order is the order the compiled code unpacks them in (see dynamics.py); later fields are not unpacked.
    wheelbase: float = 3.6           # m [R]
    cg_to_front: float = 1.97        # m, 45.3% of the weight on the front axle [T]
    cg_height: float = 0.30          # m [E]
    track_width: float = 1.60        # m between tyre centres [T]
    mass: float = 805.0              # kg, 800 [R] + 5 of qualifying fuel [E]
    yaw_inertia: float = 1100.0      # kg m^2 [E]
    max_steer: float = 0.35          # rad at the road wheels [E]
    steer_rate: float = 1.2          # rad/s [E]
    mu_front: float = 2.37           # peak friction at LOAD_REFERENCE [F], effective: includes road camber and dips
    mu_rear: float = 2.58            # [F]
    mu_load: float = 9.2e-5          # 1/N, friction lost per newton of tyre load [F]
    tyre_b: float = 14.0             # Pacejka stiffness factor, peak at 8.2 degrees [E]
    tyre_c: float = 1.5              # Pacejka shape factor [E]
    tyre_e: float = 0.3              # Pacejka curvature factor [E]
    lift_area: float = 5.6           # m^2, downforce = 0.5 rho A v^2 [F]
    aero_front: float = 0.44         # share of downforce on the front axle [E]
    drag_area: float = 0.99          # m^2 [F], only its ratio to power is well determined
    drs_drag: float = 0.84           # drag factor with the flap open [F]
    drs_rear_lift: float = 0.75      # rear downforce factor with the flap open [E]
    rolling: float = 0.015           # rolling resistance per newton of load [E]
    power: float = 555e3             # W at the rear wheels, lap average [F]; really more at low speed, less once the battery is used
    rotating: float = 1.06           # wheels and drivetrain also have to be spun up [T]
    brake_force: float = 40e3        # N at full pedal [E]
    brake_front: float = 0.57        # share of braking done by the front axle [E]
    traction: float = 0.60           # share of the rear grip that can drive the car [M], 1.1-1.4 g at 90-110 km/h in real laps
    brake_grip: float = COMBINED_CAP  # share of an axle's grip that can brake the car; an axle braking that hard is used up
    # ---- not unpacked by the compiled code
    gear_m_per_rev: tuple[float, ...] = (0.145, 0.195, 0.224, 0.269, 0.316, 0.365, 0.416, 0.471)  # [M], 1st is [E]
    substeps: int = 20               # per 0.05 s control step
    length: float = 5.6
    width: float = 2.0

    dynamic = True  # not a field: tells BatchSim which model to run

    def __post_init__(self):
        if not 0 < self.brake_grip <= COMBINED_CAP:  # also catches NaN
            raise ValueError(f"brake_grip must be above 0 and at most {COMBINED_CAP}, got {self.brake_grip}")

    def array(self) -> np.ndarray:
        names = [f.name for f in fields(self)]
        return np.array([getattr(self, n) for n in names[: names.index("gear_m_per_rev")]], dtype=np.float64)

    def gears(self) -> np.ndarray:
        return np.array(self.gear_m_per_rev, dtype=np.float64)

    # ---------------------------------------------------------------- limits at a steady speed

    def axle_loads(self, v, accel=0.0):
        lift = 0.5 * AIR_DENSITY * self.lift_area * np.square(v)
        shift = self.mass * accel * self.cg_height / self.wheelbase
        weight = self.mass * GRAVITY
        front = weight * (1 - self.cg_to_front / self.wheelbase) + self.aero_front * lift - shift
        rear = weight * self.cg_to_front / self.wheelbase + (1 - self.aero_front) * lift + shift
        return np.maximum(front, MIN_AXLE_LOAD), np.maximum(rear, MIN_AXLE_LOAD)

    def axle_grip(self, mu, load, lateral):
        """Largest force of one axle: friction falls with load, and unequal left/right loads waste some."""
        moved = np.minimum(0.5 * self.mass * np.abs(lateral) * self.cg_height / self.track_width, load / 2)
        return (mu + self.mu_load * LOAD_REFERENCE) * load - self.mu_load * (load**2 / 2 + 2 * moved**2)

    def drag_force(self, v):
        front, rear = self.axle_loads(v)
        return 0.5 * AIR_DENSITY * self.drag_area * np.square(v) + self.rolling * (front + rear)

    @cached_property
    def _tables(self) -> dict[str, np.ndarray]:
        v = np.arange(TABLE_TOP + 1, dtype=float)
        corner, launch, stop = np.full_like(v, 15.0), np.full_like(v, 8.0), np.full_like(v, 15.0)
        ahead, behind = self.cg_to_front, self.wheelbase - self.cg_to_front
        drag = self.drag_force(v)
        for _ in range(60):  # load transfer depends on the acceleration it limits
            front, rear = self.axle_loads(v)
            front_grip = self.axle_grip(self.mu_front, front, corner)
            rear_grip = np.sqrt(np.maximum(self.axle_grip(self.mu_rear, rear, corner) ** 2 - drag**2, 1.0))
            limit = np.minimum(front_grip / behind, rear_grip / ahead) * self.wheelbase / self.mass
            corner = 0.5 * (corner + limit)
            _, rear = self.axle_loads(v, launch)
            launch = 0.5 * (launch + self.traction * self.axle_grip(self.mu_rear, rear, 0.0) / self.mass / self.rotating)
            front, rear = self.axle_loads(v, -stop)
            brakes = (np.minimum(self.brake_force * self.brake_front, self.brake_grip * self.axle_grip(self.mu_front, front, 0.0))
                      + np.minimum(self.brake_force * (1 - self.brake_front), self.brake_grip * self.axle_grip(self.mu_rear, rear, 0.0)))
            stop = 0.5 * (stop + brakes / self.mass / self.rotating)
        return {"v": v, "corner": corner, "launch": launch, "stop": stop, "drag": drag / self.mass}

    @property
    def grip_table(self) -> np.ndarray:
        """Cornering limit in m/s^2 at 0, 1, 2 ... m/s."""
        return self._tables["corner"]

    def _at(self, name: str, v):
        if isinstance(v, float):  # a race asks for one car hundreds of times in a step: the sum of np.interp, without its overhead
            table = self._lists[name]
            k = min(int(v), TABLE_TOP) if v > 0.0 else 0
            return table[k] if k >= TABLE_TOP or v <= 0.0 else (table[k + 1] - table[k]) * (v - k) + table[k]
        return np.interp(v, self._tables["v"], self._tables[name])

    @cached_property
    def _lists(self) -> dict[str, list[float]]:
        return {name: table.tolist() for name, table in self._tables.items()}

    def grip(self, v):
        """Steady cornering limit, m/s^2."""
        return self._at("corner", v)

    def grip_on_hill(self, v, crest, bank, curvature):
        """Cornering limit where the road dips or crests (1/m) or is banked (rad, + = left edge higher)."""
        lift = 0.5 * AIR_DENSITY * self.lift_area * np.square(v) / self.mass
        pressed = np.square(v) * (crest - curvature * np.sin(bank))
        share = np.maximum(GRAVITY * np.cos(bank) + pressed + lift, 0.1 * GRAVITY) / (GRAVITY + lift)
        return np.maximum(self.grip(v) * share - GRAVITY * np.sin(bank) * np.sign(curvature), 0.1 * GRAVITY)

    def traction_pedal(self, v, free):
        """Throttle that uses the share `free` (0..1) of what the rear tyres can put down."""
        return np.minimum(1.0, free * self._at("launch", v) * self.mass * self.rotating * np.maximum(v, 1.0) / self.power)

    def speeding_up(self, v, free, flap=False):
        """Full-throttle acceleration when `free` (0..1) of the grip is left over from cornering."""
        saved = 0.5 * AIR_DENSITY * self.drag_area * (1 - self.drs_drag) * v**2 / self.mass if flap else 0.0
        return min(self.power / max(v, 1.0) / self.mass / self.rotating, self._at("launch", v) * free) - self._at("drag", v) + saved

    def slowing_down(self, v, free):
        return self._at("stop", v) * free + self._at("drag", v)
