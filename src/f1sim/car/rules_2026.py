"""The 2026 Formula 1 car, "f1-2026": half electric, wings that open on every straight, smaller and lighter.

A car of its own. Everything not named here comes from "f1-2025-calibrated", so an error of that car is in this one too.
Only what the rules changed is changed. One thing was chosen by 2026 laps: of the two published figures for downforce, the
pole times of the fit circuits ask for 30% less, not 15%. Nothing else was fitted (tools/check_2026.py).

[R] published, [P] physics, [E] estimate.
[1] FIA 2026 technical regulations: issue 17 C2.3 (wheelbase at most 3400 mm, body within 950 mm of the middle); power-unit
    issue 4, 5.4.3 to 5.4.8 (fuel 3000 MJ/h, below 10,500 rpm 0.27 x rpm + 165; ERS-K 350 kW; the store swings 4 MJ)
[2] mayahtt.com "Chasing 400 km/h": electric power 1800 - 5v kW (v in km/h) below 340, 6900 - 20v below 345, then none; in override
    7100 - 20v below 355. Drag area 0.88 m^2 with the wings shut and 0.69 open: only the ratio is used
[3] formula1.com "FIA unveils ... 2026 and beyond" and "2026 regulations explained: aerodynamics": 768 kg, 55% less drag,
    30% less downforce, tyres 25 mm (front) and 30 mm (rear) narrower. Straight mode wherever a straight lasts over 3 s
[4] motorsport.com 10664812, an FIA forecast of 2024 for the final rules: about 15% less downforce. Not used, see above
[5] motorsport.com 10593023: combustion engine from 550-560 kW down to 400 kW
[6] fia.com "Refinements to the 2026 regulations", from Miami on: 7 MJ (before: 8) recharged a lap in qualifying, less at some
    circuits (5 at Monza, autosport.com 10851943), recharging at
    full throttle ("superclip") at up to 350 kW and for about 2 to 4 s a lap
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .condition_params import ConditionParams
from .dynamic import AIR_DENSITY, LOAD_REFERENCE, DynamicCar

ELECTRIC_W = 350e3                    # [R][1]
STORE_J, RECHARGE_J = 4e6, 7e6        # [R][1], [R][6]
CLIP_S = 3.0                          # s a lap of recharging at full throttle, 2 to 4 [R][6]
OLD_ENGINE_W, NEW_ENGINE_W = 555e3, 400e3   # [R][5]
CALIBRATED_ENGINE_W = 596e3           # that same old engine in our books, which hold 12% of driveline loss [F]
ENGINE_W = CALIBRATED_ENGINE_W * NEW_ENGINE_W / OLD_ENGINE_W
DRIVELINE = 0.88                      # as sim/wearing.py
STRAIGHT_S, STRAIGHT_G = 3.0, 1.5     # s [R][3]; sideways acceleration that still counts as straight [E]
KINK_S, KINK_G = 0.5, 2.0             # a bend this short and this gentle does not end a straight [E]
OLD_WIDTHS, NEW_WIDTHS = (305.0, 405.0), (280.0, 375.0)   # mm, front and rear [R][3]


def electric_limit(v, override=False):
    """W that the motor may give at `v` m/s [R][2]."""
    kmh = 3.6 * np.abs(np.asarray(v, dtype=float))
    usual = np.minimum(1800 - 5 * kmh, 6900 - 20 * kmh)
    return 1e3 * np.clip(np.where(override, 7100 - 20 * kmh, usual), 0, ELECTRIC_W / 1e3)


@dataclass(frozen=True)
class Car2026(DynamicCar):
    """`power` is a lap average, for simulations without wear, as in every DynamicCar; with them see `power_unit`."""
    straight_front_lift: float = 0.60   # front downforce factor with the wings open; `drs_...` are the other factors [E]

    straight_mode = True  # not a field: the wings may open for every car, not only within a second of another

    def power_unit(self, params: ConditionParams) -> ConditionParams:
        """`params` with this car's engine, motor, store and mass. No turbine feeds the store any more. A lap has no limit
        for what the motor spends, only for what it takes back."""
        return replace(params, engine_power=ENGINE_W, dry_mass=768.0, max_fuel=70.0, max_fuel_flow=73.0,  # 3000 MJ/h at 41 MJ/kg [E]
                       mguk_power=ELECTRIC_W, deploy_limit=1e9, harvest_limit=RECHARGE_J, store_capacity=STORE_J,
                       mguh_power=0.0, mguh_direct=0.0)

    def speeding_up(self, v, free, flap=False, motor=None):
        """`motor`: share of the electric power that may be used at this speed; negative recharges at full throttle."""
        if motor is None:
            return super().speeding_up(v, free, flap)
        watts = motor * (float(electric_limit(v)) if motor > 0 else ELECTRIC_W)
        saved = 0.5 * AIR_DENSITY * self.drag_area * (1 - self.drs_drag) * v**2 / self.mass if flap else 0.0
        pull = DRIVELINE * (ENGINE_W + watts) / max(v, 1.0) / self.mass / self.rotating
        return min(pull, self._at("launch", v) * free) - self._at("drag", v) + saved


def from_2025(old: DynamicCar) -> Car2026:
    """The rule changes applied to the car of 2025."""
    shorter, narrower = 3.4 / old.wheelbase, [a / b for a, b in zip(OLD_WIDTHS, NEW_WIDTHS)]
    mass = old.mass - 800.0 + 768.0
    mu = [m - old.mu_load * LOAD_REFERENCE * (n - 1) for m, n in zip((old.mu_front, old.mu_rear), narrower)]
    return Car2026(
        wheelbase=3.4, cg_to_front=old.cg_to_front * shorter, cg_height=old.cg_height, track_width=old.track_width - 0.09,
        mass=mass, yaw_inertia=old.yaw_inertia * mass / old.mass * shorter**2,                                          # [P]
        # A tyre's friction falls with the load on each mm of its width [P]; the rubber is taken to be the same [E]
        mu_front=mu[0], mu_rear=mu[1], mu_load=old.mu_load * sum(narrower) / 2,
        lift_area=0.70 * old.lift_area, aero_front=old.aero_front,                                                      # [R][3]
        drag_area=0.45 * old.drag_area * 0.88 / 0.69, drs_drag=0.69 / 0.88, drs_rear_lift=0.60,   # 55% less when open [R][2][3]
        power=530e3,                                                    # W at the wheels, lap average: 378 of the engine, about 150 of the motor [E]
        traction=old.traction, brake_grip=old.brake_grip, gear_m_per_rev=old.gear_m_per_rev, length=5.4, width=1.9)


def _lasting(places: np.ndarray, seconds: np.ndarray, least: float) -> np.ndarray:
    """`places` without the stretches that take less than `least` s."""
    first = int(np.argmin(places))                 # begin outside one, so that none is cut in two
    turned, seconds = np.roll(places, -first), np.roll(seconds, -first)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], turned, [False]]).astype(int)))
    for a, b in zip(edges[::2], edges[1::2]):
        turned[a:b] = seconds[a:b].sum() > least
    return np.roll(turned, first)


def straight_zones(track, car, speed: np.ndarray) -> np.ndarray:
    """True at the stations where the wings may open: straights that last over 3 s at `speed` [R][3]. The FIA draws the
    real zones by hand for every circuit; these come from the shape of the road."""
    ds = np.append(np.diff(track.s), track.length - track.s[-1])
    slowing = np.roll(speed, -1) ** 2 - speed**2 < -2 * 2.0 * ds
    sideways = speed**2 * np.abs(track.curvature) / 9.81
    straight = (sideways < STRAIGHT_G) & ~slowing
    if straight.all() or not straight.any():
        return straight
    straight |= ~_lasting(~straight, ds / speed, KINK_S) & (sideways < KINK_G) & ~slowing
    return _lasting(straight, ds / speed, STRAIGHT_S)
