"""The plan of a driver who knows his car's limits as the simulator has them: speeds along a line, and where the car may be.

For the corrected car and that of 2026 only (`is_sharp`). `speed_profile` in car/params.py treats the car as a point: at the
cornering limit it has nothing left for the throttle, and turning costs no speed. The simulated car differs in two ways [P]:
  * tyres push square to themselves, so a car in a bend is slowed by its slip angle: about 3 m/s^2 at the limit;
  * the front is the axle that lets go, the rear has some 8% to spare, and so 0.3 to 0.4 of its traction even at the limit.
`profile` knows both, and takes another share of the grip at every place, which practice.py finds out by driving.

`edges` says how near the lines the middle of the car may come. Beside a kerb of up to 3 cm or 1 m of asphalt it runs up to
the white line, with the outer wheels past it as in reality; it keeps off tall kerbs and stays inside the lines at walls.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from numba import njit

from f1sim.car.dynamic import AIR_DENSITY, COMBINED_CAP, GRAVITY
from f1sim.car.params import CARS
from f1sim.track.kerbs import STEP_M, kerb_types, load_kerbs
from f1sim.track.road import WALLED
from f1sim.track.runoff import NAMES, load_runoff

from .dynamics import pacejka

TOP_SPEED = 120.0        # m/s, as in speed_profile
LEAST_SLIDE = np.radians(8.2)     # rad of slip at which the tyre holds most [E], as tyre_b and tyre_c say
HOLDS_AT = np.linspace(0.0, 1.0, 101)
TALL_M = 0.035           # a kerb is used up to where it is this high or deep: beyond, it breaks suspensions (track/kerbs.py)
KEPT_M = 0.1             # m from the car's middle to the white line that the plan keeps [F]: what the driver strays by
TALL_KEPT_M = 0.2        # m from the middle of the wheel to that place [E]
SOFT_WITHIN_M, SOFT_KEPT_M = 1.2, 0.35   # grass or gravel this near the line: the outer wheel stays farther from it [E]
WALL_KEPT_M = 0.4        # m between the car's side and a barrier [E]
INSIDE_BEND = 0.85       # of the radius of the middle of the road: the inside edge of a line stays this far from its centre at most [E]
SMOOTH_M = 30.0          # over which the edges change


def is_sharp(car) -> bool:
    """Cars whose driver plans and steers this way. The older ones and what was trained with them stay as they were."""
    return bool(car.dynamic) and car != CARS["f1-2025"]


@dataclass(frozen=True, eq=False)
class Limits:
    table: np.ndarray    # rows over whole m/s: cornering, launch, stop, drag, saved by the flap (m/s^2), rear's share, front's share
    slip: np.ndarray     # rad for each of HOLDS_AT, the share of an axle's grip that is used
    power: float         # W/kg at the wheels
    lift: float          # 1/m


@lru_cache(maxsize=64)
def limits_of(car) -> Limits:
    t = car._tables
    v, corner = t["v"], t["corner"]
    front, rear = car.axle_loads(v)
    behind = car.wheelbase - car.cg_to_front
    front_used = corner * car.mass * behind / car.wheelbase / car.axle_grip(car.mu_front, front, corner)
    rear_used = corner * car.mass * car.cg_to_front / car.wheelbase / car.axle_grip(car.mu_rear, rear, corner)
    saved = 0.5 * AIR_DENSITY * car.drag_area * (1 - car.drs_drag) * v**2 / car.mass
    angles = np.linspace(0, LEAST_SLIDE, 400)
    slip = np.interp(HOLDS_AT, pacejka(angles, car.tyre_b, car.tyre_c, car.tyre_e), angles)
    return Limits(np.array([corner, t["launch"], t["stop"], t["drag"], saved, rear_used, front_used]), slip,
                  car.power / car.mass / car.rotating, 0.5 * AIR_DENSITY * car.lift_area / car.mass)


@njit(cache=True)
def _look(row, v):
    i = min(int(v), len(row) - 2)
    return row[i] + min(v - i, 1.0) * (row[i + 1] - row[i])


@njit(cache=True)
def _used(v, k, crest, bank, table, lift):
    """Share of the cornering grip used at speed v on curvature k, as DynamicCar.grip_on_hill."""
    grip = _look(table[0], v)
    share = max(GRAVITY * np.cos(bank) + v * v * (crest - k * np.sin(bank) + lift), 0.1 * GRAVITY) / (GRAVITY + lift * v * v)
    return v * v * abs(k) / max(grip * share - GRAVITY * np.sin(bank) * np.sign(k), 0.1 * GRAVITY)


@njit(cache=True)
def _accel(v, k, road, share, table, slip, power, lift, braking):
    """Most that the car can gain, or lose when braking, in m/s^2."""
    used = min(_used(v, k, road[0], road[1], table, lift) / share, 1.0)
    at = used * share * 100
    i = min(int(at), 99)
    scrub = v * v * abs(k) * (slip[i] + (at - i) * (slip[i + 1] - slip[i]))
    hill = GRAVITY * np.sin(road[2])
    if braking:
        return max(_look(table[2], v) * share * np.sqrt(1 - used**2) + _look(table[3], v) + scrub + hill, 0.0)
    rear = min(used * _look(table[5], v), 1.0)
    pull = min(_look(table[1], v) * share * np.sqrt(1 - rear**2), power / max(v, 1.0))
    return pull + road[3] * _look(table[4], v) - _look(table[3], v) - scrub - hill


@njit(cache=True)
def profile(k, ds, road, share, table, slip, power, lift):
    """(speed, acceleration, seconds) along a closed line. `road`: columns crest, bank, slope, flap; `share` of the grip."""
    n = len(k)
    v = np.empty(n)
    for i in range(n):
        x = TOP_SPEED
        for _ in range(40):
            x = min(TOP_SPEED, 0.5 * (x + x / np.sqrt(max(_used(x, k[i], road[i, 0], road[i, 1], table, lift) / share[i], 1e-9))))
        v[i] = x
    for step in range(2 * n):
        a, b = step % n, (step + 1) % n
        gain = _accel(v[a], k[a], road[a], share[a], table, slip, power, lift, False)
        v[b] = min(v[b], np.sqrt(max(1.0, v[a] ** 2 + 2 * gain * ds[a])))
    for step in range(2 * n, 0, -1):
        a, b = (step - 1) % n, step % n
        v[a] = min(v[a], np.sqrt(v[b] ** 2 + 2 * _accel(v[b], k[b], road[b], share[b], table, slip, power, lift, True) * ds[a]))
    after = np.roll(v, -1)
    return v, (after**2 - v**2) / (2 * ds), np.sum(2 * ds / (v + after))


def plan_speeds(line, car, share, flap, hills):
    """`profile` for a racing Line; `share`: one number or one per point."""
    t, n = limits_of(car), len(line.s)
    road = np.column_stack([hills.crest, hills.bank, hills.slope, np.asarray(flap, dtype=float)])
    ds = np.append(np.diff(line.s), line.length - line.s[-1])
    return profile(np.asarray(line.curvature, dtype=float), ds, road, np.broadcast_to(np.asarray(share, dtype=float), n).copy(),
                   t.table, t.slip, t.power, t.lift)


def edges(road, car, ground: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(left, right): m from the white line that the middle of the car keeps at each station; the wheels may run over it."""
    track, half = road.track, 0.5 * car.width
    beside, kerbs = load_runoff(track), load_kerbs(track)
    kept = np.full((len(track.s), 2), KEPT_M)
    if not ground or beside is None or kerbs is None:   # grass, or nothing is known: no wheel leaves the road
        kept[:] = 0.5 * car.track_width + KEPT_M
    else:
        steep = np.abs(kerb_types().heights) > TALL_M   # up or down: a wheel that drops off takes the rear's grip with it
        reach = np.where(steep.any(axis=1), steep.argmax(axis=1) * STEP_M, np.inf)[kerbs.kind]   # m that a wheel may go over it
        kept = np.maximum(kept, 0.5 * car.track_width - reach + TALL_KEPT_M)
        band = (beside.until < SOFT_WITHIN_M).sum(axis=2, keepdims=True)
        ground = np.take_along_axis(beside.surface, np.minimum(band, beside.surface.shape[2] - 1), axis=2)[..., 0]
        soft = (ground != NAMES.index("asphalt")) & (kerb_types().width[kerbs.kind] < SOFT_WITHIN_M)
        kept = np.maximum(kept, np.where(soft, SOFT_KEPT_M, 0.0))
        kept = np.maximum(kept, half + WALL_KEPT_M - beside.barrier)
    if track.name in WALLED:   # where its walls stand is less well known than elsewhere
        kept = np.maximum(kept, half)
    reach = int(np.ceil(SMOOTH_M / (track.length / len(track.s))))
    around = np.arange(-reach, reach + 1)
    widest = np.max([np.roll(kept, j, axis=0) for j in around], axis=0)
    smooth = np.mean([np.roll(widest, j, axis=0) for j in around], axis=0)
    return smooth[:, 0], smooth[:, 1]


@lru_cache(maxsize=32)
def usable(road, car, ground: bool = True):
    """The same Road between the `edges`, for a search of a line that may use all of it."""
    left, right = edges(road, car, ground)
    track = road.track
    # Beyond the middle of a hairpin the inside edge would turn back on itself, and a line could cross it unseen.
    most_left, most_right = (INSIDE_BEND / np.maximum(way * track.curvature, 1e-9) for way in (1, -1))
    return replace(road, track=replace(track, w_left=np.minimum(track.w_left - left, most_left),
                                       w_right=np.minimum(track.w_right - right, most_right)))


__all__ = ["COMBINED_CAP", "HOLDS_AT", "edges", "is_sharp", "limits_of", "plan_speeds", "profile", "usable"]
