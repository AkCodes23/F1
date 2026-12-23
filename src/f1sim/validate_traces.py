"""Real and simulated laps in one form, for validate_corners.

Places are metres along the centreline. A real lap has to be laid on the road first, because its positions come in
axes of their own. A simulated lap is cut down to the samples a real one has (`seen_like`), so that both are equally
blurred. Numbers marked [E] are estimates, [M] measured.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from f1sim.car.params import GRAVITY, HillsAlong
from f1sim.track.road import load_road
from f1sim.validate import REFERENCE, cached_line, ideal_lap, real_lap

BRAKE_ON = 5.0           # % of simulated pedal that counts as "on"; the real threshold is not published [E]
LEAST_LINE_M = 1.0       # no sideways place is trusted further than this [E]
SEARCH_M, FIT_PASSES, SETTLE_PASSES = 80.0, 80, 40
CLOCK_S = 0.06           # the speed log runs this much behind the position log: best agreement of driven and logged metres on 23 of 24
                         # circuits, 14 drivers each, 0.04 to 0.08 s [M]. At 300 km/h that is 5 m: without it real cars seem to brake later
DRIFT_S = 2.0            # distance follows the speed log within this time and the position log beyond it [E]


class NoLap(ValueError):
    """There is no lap here that can be compared."""


@dataclass(frozen=True, eq=False)
class Trace:
    """One lap, real or simulated."""
    lap_s: float
    t: np.ndarray
    s: np.ndarray         # m along the centreline, increasing, about 0 at the start of the lap
    v: np.ndarray         # m/s
    throttle: np.ndarray  # %
    brake: np.ndarray     # bool
    gear: np.ndarray      # NaN where unknown
    x: np.ndarray
    y: np.ndarray
    offset: np.ndarray    # m left of the centreline
    steer: np.ndarray     # deg at the road wheels, NaN where unknown (always for a real lap)
    place_error: float = 0.0  # m along the road
    line_error: float = 0.0   # m across it


ARRAYS = ("t", "s", "v", "throttle", "brake", "gear", "x", "y", "offset", "steer")
STEPPED = ("brake", "gear")   # these jump; they must not be interpolated


# ------------------------------------------------------------------ the real lap

def real_trace(circuit: str, track) -> Trace:
    d = np.genfromtxt(REFERENCE / f"{circuit}.csv", delimiter=",", names=True)
    lap_s, t, v = real_lap(circuit).time_s, d["time"], d["speed"] / 3.6
    driven = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
    driven -= np.interp(0.0, t, driven)
    driven *= track.length / np.interp(lap_s, t, driven)
    where = np.column_stack([np.interp(t - CLOCK_S, t, d[axis]) for axis in "xy"])   # where the car was when it drove `v`
    xy, place, offset, outside = lay_on_road(track, where, driven)
    # Single positions jump by metres because their clock differs; the speed is smooth but drifts. Use both.
    near = np.exp(-0.5 * ((t[:, None] - t) / DRIFT_S) ** 2)
    s = np.maximum.accumulate(driven + near @ (place - driven) / near.sum(axis=1))
    lap = (t >= 0) & (t <= lap_s)
    return Trace(lap_s, t[lap], s[lap], v[lap], d["throttle"][lap], d["brake"][lap] > 0, d["gear"][lap], xy[lap, 0],
                 xy[lap, 1], offset[lap], np.full(lap.sum(), np.nan), float(np.median(np.abs(place - s)[lap])),
                 max(LEAST_LINE_M, float(np.percentile(np.abs(outside[lap]), 95))))


def lay_on_road(track, raw: np.ndarray, guess: np.ndarray):
    """Turn, scale and shift logged positions onto the road: (points, distance, offset, metres outside the road).

    First against the centreline, then only so that as little as possible lies outside the road, because a
    driven line is no centreline. The log has its own axes, and its scale is up to 1% off.
    """
    target = np.column_stack([np.interp(guess, track.s, track.centre[:, k], period=track.length) for k in (0, 1)])
    for k in range(FIT_PASSES + SETTLE_PASSES):
        points = _similar(raw, target)
        place, offset = _project(track, points, guess)
        right, left = (np.interp(place, track.s, w, period=track.length) for w in (track.w_right, track.w_left))
        outside = np.maximum(offset - left, 0) + np.minimum(offset + right, 0)
        pull = offset if k < FIT_PASSES else np.clip(outside, -1, 1)
        normal = np.column_stack([np.interp(place, track.s, track.normal[:, j], period=track.length) for j in (0, 1)])
        target = points - normal * pull[:, None]
    return points, place, offset, outside


def _similar(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`a` after the rotation, scaling and shift that bring it closest to b."""
    a0, b0 = a - a.mean(axis=0), b - b.mean(axis=0)
    u, sizes, vt = np.linalg.svd(a0.T @ b0)
    flip = np.array([1.0, np.sign(np.linalg.det(vt.T @ u.T))])  # no mirror images
    return a0 @ ((vt.T * flip) @ u.T).T * (sizes * flip).sum() / (a0**2).sum() + b.mean(axis=0)


def _project(track, points: np.ndarray, guess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance (continuing `guess`, not wrapped) and offset. Searching near the guess keeps crossings apart."""
    n = len(track.s)
    reach = int(SEARCH_M * n / track.length)
    near = (np.searchsorted(track.s, guess % track.length)[:, None] + np.arange(-reach, reach + 1)) % n
    gap = ((points[:, None] - track.centre[near]) ** 2).sum(axis=2)
    best = near[np.arange(len(points)), gap.argmin(axis=1)]
    rel = points - track.centre[best]
    s = track.s[best] + (rel * track.tangent[best]).sum(axis=1)
    return guess + track.wrap_delta(s - guess), (rel * track.normal[best]).sum(axis=1)


# ------------------------------------------------------------------ the simulated lap

def flying_lap(table: dict[str, np.ndarray], length: float) -> Trace:
    """Fastest complete lap without leaving the track in a telemetry table, a standing start not counted."""
    if not {"gear", "lap", "lap_time", "steer_angle"} <= set(table):
        raise NoLap("this check needs telemetry of a dynamic car (--car f1-2025)")
    stint, lap, clock = table["stint"], table["lap"], table["time"] - table["lap_time"]  # clock: when the lap began
    best, rows = np.inf, None
    for last in np.flatnonzero((np.diff(lap) == 1) & (np.diff(stint) == 0) & (lap[:-1] >= 1)):
        these = np.flatnonzero((stint == stint[last]) & (lap == lap[last]))
        seconds = clock[last + 1] - clock[last]
        if clock[last] > 0.01 and not table["off_track"][these].any() and seconds < best:
            best, rows = seconds, these
    if rows is None:
        raise NoLap("no complete flying lap")
    c = {name: np.asarray(column)[rows] for name, column in table.items()}
    return Trace(float(best), c["lap_time"], _unwrapped(c["distance"], length), c["speed"] / 3.6, c["throttle"],
                 c["brake"] > BRAKE_ON, c["gear"], c["x"], c["y"], c["offset"], c["steer_angle"])


def ideal_trace(circuit: str, car) -> Trace:
    """The ideal lap with the pedals it would need, worked out from its forces [E]. It has no gears."""
    line, road = cached_line(circuit, car), load_road(circuit, car)
    _, v, seconds = ideal_lap(circuit, car)
    ds, after = line.length / len(v), np.roll(v, -1)
    accel = (after**2 - v**2) / (2 * ds) + GRAVITY * np.sin(HillsAlong(road, line).slope)
    force = (accel + car.drag_force(v) / car.mass) * car.mass * car.rotating
    unknown = np.full(len(v), np.nan)
    return Trace(seconds, np.concatenate([[0.0], np.cumsum(2 * ds / (v + after))[:-1]]),
                 _unwrapped(line.station_s, road.track.length), v, 100 * np.clip(force * v / car.power, 0, 1),
                 -100 * force / car.brake_force > BRAKE_ON, unknown, line.points[:, 0], line.points[:, 1], line.offset, unknown)


def drive(circuit: str, car, driver=None, limit_s: float = 400.0) -> dict[str, np.ndarray]:
    """Telemetry table of a standing and a flying lap. `driver(sim)` returns act(); default: the expert."""
    from f1sim.sim.batch import BatchSim  # compiled code, only loaded when something is driven
    from f1sim.sim.expert import ExpertDriver
    from f1sim.sim.limit_plan import is_sharp
    from f1sim.sim.runoff import RunOff
    from f1sim.sim.telemetry import Telemetry

    ground = [RunOff()] if is_sharp(car) else []   # his line uses the kerbs; the older cars' laps were measured with grass
    sim = BatchSim([circuit], 1, car, effects=ground)
    act, telemetry = driver(sim) if driver else ExpertDriver(sim).act, Telemetry(sim)
    while sim.laps[0] < 2 and not sim.off[0] and sim.t[0] < limit_s:
        sim.step(act())
        telemetry.record()
    return telemetry.table(0)


def _unwrapped(s: np.ndarray, length: float) -> np.ndarray:
    s = np.unwrap(s, period=length)
    return np.maximum.accumulate(s - length * round(s[0] / length))


def looped(lap: Trace, length: float) -> Trace:
    """The lap with a copy before and after it, so that a corner near the line has an approach and an exit."""
    shift = {"t": lap.lap_s, "s": length}
    three = {name: np.concatenate([getattr(lap, name) + k * shift[name] if name in shift else getattr(lap, name)
                                   for k in (-1, 0, 1)]) for name in ARRAYS}
    return replace(lap, **three | {"s": np.maximum.accumulate(three["s"])})  # the ends may overlap by a metre


def seen_like(lap: Trace, real: Trace, length: float) -> Trace:
    """The lap as the real logger would show it: only at the places where the real lap has a sample."""
    loop = looped(lap, length)
    last = np.clip(np.searchsorted(loop.s, real.s, side="right") - 1, 0, None)
    return replace(lap, **{name: getattr(loop, name)[last] if name in STEPPED
                           else np.interp(real.s, loop.s, getattr(loop, name)) for name in ARRAYS})


