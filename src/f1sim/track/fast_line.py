"""The racing line with the least lap time, for one car on one circuit.

`racing_line` finds the path with the least curvature, which is not the fastest one: it does not know that speed
carried onto a straight counts for longer than speed in the middle of a corner. This starts from that line and moves
it sideways to lower the lap time of `speed_profile` itself.

Method, the two alternating steps of Kapania, Subosits and Gerdes 2015 (https://arxiv.org/abs/1902.00606): (1) the
fastest speeds on the present path, forwards and backwards along it; (2) a convex problem for a better path between the
edges. They minimise curvature in step 2. Here each metre's curvature weighs what it costs in lap time, from the exact
gradient of step 1, so that step 2 lowers the lap time; it is sequential convex programming with a limit on each move, as in
van den Eshof et al. 2025 (https://arxiv.org/abs/2511.13522), with a far simpler car.
The answer is a local optimum: other starts end 0.0 to 0.4 s apart [M], so two are tried, that line and the centreline.

The car of `speed_profile` is a point that may change its curvature at once. A real one has to be turned, so a small
price on yaw acceleration (TURN_PRICE) keeps the line drivable.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import astuple, dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix, diags

from f1sim.car.dynamic import AIR_DENSITY, GRAVITY
from f1sim.car.params import HillsAlong, speed_profile

from .line import EDGE_MARGIN_M, Line, _boxed_minimum, _resample, _room, _second_difference, line_through, racing_line

CACHE = Path(__file__).resolve().parents[3] / "data" / "cache" / "fast_lines"
VERSION = 1              # raise it when a change here alters the lines, so that old files are not used
STEP_M = 3.0             # spacing of the points that are moved
TURN_PRICE = 0.03        # s of lap time per (rad/s^2)^2 of yaw acceleration held for 1 s. [F]: of 0.01 to 1 the one that the
                         # expert drove fastest at Spielberg, Suzuka and Jeddah; with 0.01 it left the road at Jeddah
ROUNDS, MOVES = 6, 100   # how often the sideways directions are set anew, and most moves in between
REACH_M = 2.0            # largest sideways move at once
FIRST_CAUTION, MOST_CAUTION = 1e-3, 1e3   # s per (m/s^2)^2 of changed cornering held for 1 s: at first, and when to stop
WORTH_S = 5e-5           # a move that gains less than this is the last of its round
ROUND_WORTH_S = 2e-3    # the same for a whole round
LEAST_BEND = 5e-4        # 1/m, keeps the weight of nearly straight places finite
HOLD = 1e-6              # s/m^2, keeps the answer unique where nothing matters
TOP_SPEED = 120.0        # m/s, as in speed_profile
LEAST_FREE = 0.05        # in derivatives only: the friction circle's edge is infinitely steep


# ------------------------------------------------------------------ the car's limits, compiled

@dataclass(frozen=True, eq=False)
class _Limits:
    """A car as tables over whole m/s, read through the same methods that speed_profile calls."""
    table: np.ndarray  # rows: cornering, launch, stop, drag when driving, drag when braking, saved by the flap (m/s^2)
    power: float       # W/kg at the wheels
    lift: float        # 1/m, downforce per mass and speed squared

    @classmethod
    def of(cls, car) -> "_Limits":
        v, tiny = np.arange(131.0), 1e-6
        drag = -np.array([car.speeding_up(x, 0.0) for x in v])
        launch = (np.array([car.speeding_up(x, tiny) for x in v]) + drag) / tiny
        flap = np.array([car.speeding_up(x, 0.0, True) for x in v]) + drag if car.dynamic else np.zeros_like(v)
        coast = car.slowing_down(v, 0.0)
        power = 50.0 * (car.speeding_up(50.0, 1e6) + drag[50])
        lift = 0.5 * AIR_DENSITY * car.lift_area / car.mass if car.dynamic else 0.0
        return cls(np.array([car.grip(v), launch, car.slowing_down(v, 1.0) - coast, drag, coast, flap]), power, lift)


@njit(cache=True)
def _look(row, v):
    i = min(int(v), len(row) - 2)
    return row[i] + min(v - i, 1.0) * (row[i + 1] - row[i])


@njit(cache=True)
def _used(v, k, crest, bank, table, lift):
    """Share of the cornering grip used at speed v on curvature k; see DynamicCar.grip_on_hill."""
    grip = _look(table[0], v)
    if lift > 0.0:
        share = max(GRAVITY * np.cos(bank) + v * v * (crest - k * np.sin(bank) + lift), 0.1 * GRAVITY) / (GRAVITY + lift * v * v)
        grip = max(grip * share - GRAVITY * np.sin(bank) * np.sign(k), 0.1 * GRAVITY)
    return v * v * abs(k) / grip


@njit(cache=True)
def _pull(v, free, road, table, power, braking):
    """Acceleration, or deceleration when braking, and what one more unit of `free` adds."""
    hill = GRAVITY * np.sin(road[0])
    if braking:
        stop = _look(table[2], v)
        most = stop * free + _look(table[4], v) + hill
        return (most, stop) if most > 0 else (0.0, 0.0)
    launch, limit = _look(table[1], v), power / max(v, 1.0)
    rest = road[3] * _look(table[5], v) - _look(table[3], v) - hill
    return (launch * free + rest, launch) if launch * free < limit else (limit + rest, 0.0)


@njit(cache=True)
def _fastest(k, ds, road, table, power, lift):
    """speed_profile, compiled. Returns speeds, cornering limits and a tape of the steps that set a speed."""
    n = len(k)
    v = np.empty(n)
    for i in range(n):
        x = TOP_SPEED
        for _ in range(30):
            x = min(TOP_SPEED, 0.5 * (x + x / np.sqrt(max(_used(x, k[i], road[i, 1], road[i, 2], table, lift), 1e-9))))
        v[i] = x
    corner, tape = v.copy(), np.zeros((4 * n, 2))  # speed it came from, speed it set (0: nothing set)
    for step in range(4 * n):
        braking = step >= 2 * n
        a, b, gap = _ends(step, n)
        free = np.sqrt(max(0.0, 1 - _used(v[a], k[a], road[a, 1], road[a, 2], table, lift) ** 2))
        new = np.sqrt(max(1.0, v[a] ** 2 + 2 * _pull(v[a], free, road[a], table, power, braking)[0] * ds[gap]))
        if new < v[b]:
            tape[step] = v[a], new
            v[b] = new
    return v, corner, tape


@njit(cache=True)
def _ends(step, n):
    """(from, to, gap between them): two laps forwards, then two laps backwards."""
    if step < 2 * n:
        return step % n, (step + 1) % n, step % n
    i = 4 * n - step
    return i % n, (i - 1) % n, (i - 1) % n


@njit(cache=True)
def _slopes(v, k, road, table, lift):
    """Derivatives of `_used` by speed and by curvature."""
    hv, hk = 1e-3, 1e-7
    used = lambda x, y: _used(x, y, road[1], road[2], table, lift)
    return (used(v + hv, k) - used(v - hv, k)) / (2 * hv), (used(v, k + hk) - used(v, k - hk)) / (2 * hk)


@njit(cache=True)
def _gradient(k, ds, road, table, power, lift):
    """(lap time, its derivative by curvature, by distance between points, the speeds): the steps of `_fastest` in reverse."""
    n = len(k)
    v, corner, tape = _fastest(k, ds, road, table, power, lift)
    mean = v + np.roll(v, -1)
    by_ds, by_k = 2 / mean, np.zeros(n)
    by_v = -2 * ds / mean**2
    by_v = by_v + np.roll(by_v, 1)
    for step in range(4 * n - 1, -1, -1):
        before, new = tape[step]
        if new == 0.0:
            continue
        a, b, gap = _ends(step, n)
        braking = step >= 2 * n
        used = _used(before, k[a], road[a, 1], road[a, 2], table, lift)
        free = np.sqrt(max(0.0, 1 - used**2))
        pull, per_free = _pull(before, free, road[a], table, power, braking)
        pull_v = (_pull(before + 1e-3, free, road[a], table, power, braking)[0]
                  - _pull(before - 1e-3, free, road[a], table, power, braking)[0]) / 2e-3
        used_v, used_k = _slopes(before, k[a], road[a], table, lift)
        steep = -per_free * used / max(free, LEAST_FREE)
        share, by_v[b] = by_v[b] / new, 0.0
        by_v[a] += share * (before + ds[gap] * (pull_v + steep * used_v))
        by_k[a] += share * ds[gap] * steep * used_k
        by_ds[gap] += share * pull
    for i in range(n):
        if corner[i] < TOP_SPEED:
            used_v, used_k = _slopes(corner[i], k[i], road[i], table, lift)
            by_k[i] -= by_v[i] * used_k / used_v
    return np.sum(2 * ds / mean), by_k, by_ds, v


# ------------------------------------------------------------------ the path

def _shape(points: np.ndarray):
    """(curvature, distance to the next point) of a closed path, and what turns their derivatives into the points'."""
    after, before = np.roll(points, -1, axis=0), np.roll(points, 1, axis=0)
    d1, d2, gap = 0.5 * (after - before), after - 2 * points + before, after - points
    speed, ds = np.hypot(*d1.T), np.hypot(*gap.T)
    k = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / speed**3

    def back(by_k, by_ds):
        c = (by_k / speed**3)[:, None]
        by_d1 = c * np.column_stack([d2[:, 1], -d2[:, 0]]) - (3 * by_k * k / speed**2)[:, None] * d1
        by_d2 = c * np.column_stack([-d1[:, 1], d1[:, 0]])
        by_gap = (by_ds / ds)[:, None] * gap
        ahead, behind = 0.5 * by_d1 + by_d2 + by_gap, by_d2 - 0.5 * by_d1
        return np.roll(ahead, 1, axis=0) + np.roll(behind, -1, axis=0) - 2 * by_d2 - by_gap

    return k, ds, back


class _Round:
    """Sideways moves from one fixed path. `cost` is lap time plus the price of turning."""

    def __init__(self, path, normal, road, limits: _Limits, price: float):
        self.path, self.normal, self.road, self.limits = path, normal, road, limits
        n, self.step = len(path), float(np.hypot(*(np.roll(path, -1, axis=0) - path).T).mean())
        bend = _second_difference(self.step, n) / np.sqrt(self.step)
        self.bend = (diags(normal[:, 0]) @ bend @ diags(normal[:, 0]) + diags(normal[:, 1]) @ bend @ diags(normal[:, 1])).tocsr()
        self.change = csr_matrix(diags([-np.ones(n), np.ones(n - 1), [1.0]], [0, 1, -(n - 1)])) / self.step
        k, ds, _ = _shape(path)
        v = _fastest(k, ds, road, limits.table, limits.power, limits.lift)[0]
        # Both with the speeds of the round's first path: (v^2 dk/ds)^2 dt, and the same for the curvature itself.
        self.turn = price * v**3 * self.step
        self.held = self.bend.T @ diags(v**3 * self.step) @ self.bend

    def cost(self, x):
        """(cost, its gradient by x, derivative of lap time by curvature, curvature)."""
        k, ds, back = _shape(self.path + self.normal * x[:, None])
        seconds, by_k, by_ds, _ = _gradient(k, ds, self.road, self.limits.table, self.limits.power, self.limits.lift)
        rate = self.change @ k
        turning = self.change.T @ (2 * self.turn * rate)
        slope = np.einsum("ij,ij->i", back(by_k + turning, by_ds), self.normal)
        return seconds + self.turn @ rate**2, slope, by_k, k

    def curved(self, by_k, k):
        """Convex model of the cost: time grows about as the root of curvature, so a parabola through it lies above."""
        weight = np.maximum(by_k * np.sign(k), 0.0) / np.maximum(np.abs(k), LEAST_BEND)
        rate = self.change @ self.bend
        return self.bend.T @ diags(weight) @ self.bend + rate.T @ diags(2 * self.turn) @ rate + HOLD * diags(np.ones(len(k)))

    def improve(self, low, high) -> np.ndarray:
        smooth = self.bend.T @ self.bend
        x = _boxed_minimum(smooth + 1e-6 * diags(np.ones(len(low))), np.zeros(len(low)), low, high)  # inside, without kinks
        caution, now = FIRST_CAUTION, self.cost(x)
        for _ in range(MOVES):
            model = self.curved(*now[2:])
            while caution <= MOST_CAUTION:
                move = _boxed_minimum(model + caution * self.held, now[1], np.maximum(low - x, -REACH_M),
                                      np.minimum(high - x, REACH_M))
                then = self.cost(x + move)
                if then[0] < now[0]:
                    break
                caution *= 4
            else:
                return x
            gain, x, now, caution = now[0] - then[0], x + move, then, caution / 3
            if gain < WORTH_S:
                return x
        return x


# ------------------------------------------------------------------ what others call

def lap_time(road, car, line: Line) -> float:
    """Seconds of the car's ideal lap on a line, with the road's hills and DRS zones if the car knows them."""
    return speed_profile(line, car, *_conditions(road, car, line))[2]


def _conditions(road, car, line):
    if not car.dynamic:
        return None, None
    return road.drs[np.searchsorted(road.track.s, line.station_s, side="right") - 1], HillsAlong(road, line)


def fast_line(road, car, margin: float = EDGE_MARGIN_M, start: Line | None = None, price: float = TURN_PRICE) -> Line:
    """The fastest line found for `car` on `road` with its centre at least `margin` (m) from the white lines.

    Never slower than `start` (default: the line of least curvature with the same margin), which is returned if
    nothing better is found. A `start` of your own should keep the margin itself, and is then the only one tried.
    """
    if not np.isfinite(margin) or abs(margin) > 10:
        raise ValueError(f"margin must be a number of metres between -10 and 10, got {margin}")
    if not (np.isfinite(price) and price > 0):
        raise ValueError(f"price must be a positive number, got {price}")
    starts = [start] if start else [racing_line(road.track, margin), line_through(road.track, road.track.centre)]
    limits = _Limits.of(car)
    found = [starts[0]] + [_improved(road, car, margin, line, limits, price) for line in starts]
    return min(found, key=lambda line: lap_time(road, car, line))  # the first of equals, so `start` if nothing is better


def _improved(road, car, margin: float, start: Line, limits: _Limits, price: float) -> Line:
    """The fastest line of several rounds from one start, whether or not it is faster than that start."""
    points, best, quickest = start.points, None, np.inf
    for _ in range(ROUNDS):
        path, tangent, _, _ = _resample(points, STEP_M)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        there = _Round(path, normal, _road_at(road, car, path), limits, price)
        points = path + normal * there.improve(*_room(road.track, path, normal, margin))[:, None]
        line = line_through(road.track, points)
        seconds = lap_time(road, car, line)
        gain = quickest - seconds
        if gain > 0:
            best, quickest = line, seconds
        if gain < ROUND_WORTH_S:
            break
    return best


def _road_at(road, car, path) -> np.ndarray:
    """Columns slope, crest, bank and DRS zone (0 or 1) at each point."""
    if not car.dynamic:
        return np.zeros((len(path), 4))
    place, hint = np.zeros(len(path)), None
    for i, (x, y) in enumerate(path):
        place[i] = hint = road.track.project(x, y, hint).s
    at = lambda values: np.interp(place, road.track.s, values, period=road.track.length)
    flap = road.drs[np.searchsorted(road.track.s, place, side="right") - 1]
    return np.column_stack([at(road.slope), at(road.crest), at(road.bank), flap.astype(float)])


def cached_fast_line(road, car, margin: float = EDGE_MARGIN_M, folder: Path = CACHE) -> Line:
    """`fast_line`, kept on disk under the road, the numbers of the car and the margin."""
    file = Path(folder) / f"{road.track.name}-{_key(road, car, margin)}.npz"
    if file.is_file():
        try:
            with np.load(file) as d:
                return Line(d["points"], d["s"], d["curvature"], float(d["length"]), d["station_s"], d["offset"])
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass  # cut short or damaged: work it out again and replace it
    line = fast_line(road, car, margin)
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(f".{os.getpid()}.part.npz")  # so that nobody reads half a file
    np.savez(part, **vars(line))
    os.replace(part, file)
    return line


def _key(road, car, margin: float) -> str:
    track, text = road.track, hashlib.sha256()
    text.update(repr((VERSION, STEP_M, TURN_PRICE, ROUNDS, MOVES, type(car).__name__, astuple(car), float(margin))).encode())
    for a in (track.centre, track.w_left, track.w_right, road.slope, road.crest, road.bank, road.drs):
        text.update(np.ascontiguousarray(a).tobytes())
    return text.hexdigest()[:16]
