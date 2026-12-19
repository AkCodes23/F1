"""The racing line: the path with the least total curvature that fits between the track edges.

It is close to, but not exactly, the fastest line; published comparisons put the difference at about 1%.
Each pass moves the path sideways from where the previous pass left it. Working from the centreline in
one go fails in hairpins, where its sideways directions bunch up on the inside.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve

EDGE_MARGIN_M = 0.7   # car centre to white line. Half a car is 1.0 m, so the outer wheel may use 0.3 m of kerb (estimate)
COARSE_M = 4.0        # spacing of the points that are solved for
FINE_M = 2.0          # spacing of the finished line
PASSES = 12
MAX_MOVE_M = 4.0      # per pass, because straight sideways steps only approximate the new path
SMOOTHING = 1e-9      # keeps the answer unique on straights, where many paths are equally smooth
EDGE_REACH = 40       # stations either side searched for the track edge


@dataclass(frozen=True, eq=False)
class Line:
    points: np.ndarray     # (N, 2)
    s: np.ndarray          # (N,) distance along the line itself
    curvature: np.ndarray  # (N,) 1/m, + = left
    length: float
    station_s: np.ndarray  # (N,) distance along the centreline at each point
    offset: np.ndarray     # (N,) metres left of the centreline


def line_through(track, points: np.ndarray, spacing: float = FINE_M) -> Line:
    """A smooth closed line through `points`, sampled evenly and starting at the track's start line."""
    path, _, curvature, length = _resample(points, spacing)
    s = np.arange(len(path)) * length / len(path)
    station_s, offset = np.zeros(len(path)), np.zeros(len(path))
    hint = None
    for i, (x, y) in enumerate(path):
        found = track.project(x, y, hint)
        station_s[i], offset[i], hint = found.s, found.lateral, found.s
    return Line(path, s, curvature, length, station_s, offset)


def racing_line(track, margin: float = EDGE_MARGIN_M) -> Line:
    points = track.centre
    for _ in range(PASSES):
        path, tangent, _, length = _resample(points, COARSE_M)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        low, high = _room(track, path, normal, margin)
        bend = _second_difference(length / len(path), len(path))
        across = [bend @ diags(normal[:, k]) for k in (0, 1)]
        hessian = across[0].T @ across[0] + across[1].T @ across[1] + SMOOTHING * diags(np.ones(len(path)))
        pull = across[0].T @ (bend @ path[:, 0]) + across[1].T @ (bend @ path[:, 1])
        points = path + normal * _boxed_minimum(hessian, pull, low, high)[:, None]
    return line_through(track, points)


def _resample(points: np.ndarray, spacing: float):
    """Even points on a smooth closed curve: (points, unit tangent, curvature, length)."""
    closed = np.vstack([points, points[:1]])
    for _ in range(2):  # the second round spaces the points by true length
        knots = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
        curve = CubicSpline(knots, closed, bc_type="periodic")
        count = int(round(knots[-1] / spacing))
        u = np.linspace(0, knots[-1], count, endpoint=False)
        closed = np.vstack([curve(u), curve(0.0)])
    d1, d2 = curve(u, 1), curve(u, 2)
    speed = np.hypot(*d1.T)
    curvature = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / speed**3
    return closed[:-1], d1 / speed[:, None], curvature, float(knots[-1])


def _room(track, path: np.ndarray, normal: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """How far each point may move right (negative) and left before `margin` from an edge is reached."""
    n = len(track.s)
    near, hint = np.zeros(len(path), dtype=int), None
    for i, (x, y) in enumerate(path):
        hint = track.project(x, y, hint).s
        near[i] = np.searchsorted(track.s, hint, side="right") - 1
    stations = (near[:, None] + np.arange(-EDGE_REACH, EDGE_REACH)) % n
    left = _nearest_crossing(path, normal, track.left, stations) - margin
    right = -_nearest_crossing(path, -normal, track.right, stations) + margin
    middle = 0.5 * (left + right)
    left, right = np.maximum(left, middle + 0.05), np.minimum(right, middle - 0.05)  # narrower than the margins
    # Limit the move, but never so that a point outside the limits cannot get back in.
    return np.where(right > 0, right, np.maximum(right, -MAX_MOVE_M)), np.where(left < 0, left, np.minimum(left, MAX_MOVE_M))


def _nearest_crossing(path, direction, edge, stations) -> np.ndarray:
    """Distance from each point along `direction` to the edge; slightly negative if already past it."""
    a, b = edge[stations], edge[(stations + 1) % len(edge)]
    rel, seg = a - path[:, None], b - a
    den = direction[:, None, 0] * seg[..., 1] - direction[:, None, 1] * seg[..., 0]
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    along = (rel[..., 0] * seg[..., 1] - rel[..., 1] * seg[..., 0]) / den
    where = (rel[..., 0] * direction[:, None, 1] - rel[..., 1] * direction[:, None, 0]) / den
    hit = (where >= 0) & (where <= 1) & (along > -2.0)
    return np.where(hit, along, np.inf).min(axis=1).clip(max=30.0)


def _second_difference(step: float, n: int) -> csr_matrix:
    one = np.ones(n) / step**1.5  # so that the squared sum is the integral of curvature squared
    return diags([-2 * one, one[1:], one[1:], one[:1], one[:1]], [0, 1, -1, -(n - 1), n - 1], format="csr")


def _boxed_minimum(hessian, linear: np.ndarray, low: np.ndarray, high: np.ndarray, rounds: int = 60) -> np.ndarray:
    """x that minimises x'Hx/2 + linear'x with low <= x <= high (primal-dual interior point method)."""
    x = 0.5 * (low + high)
    scale = max(np.abs(hessian @ x + linear).max(), 1e-12)
    push_low, push_high = np.full_like(x, scale), np.full_like(x, scale)
    for _ in range(rounds):
        room_low, room_high = x - low, high - x
        gap = (push_low @ room_low + push_high @ room_high) / (2 * len(x))
        if gap < 1e-9 * scale:
            break
        aim = 0.1 * gap
        step = spsolve((hessian + diags(push_low / room_low + push_high / room_high)).tocsc(),
                       -(hessian @ x + linear) + aim / room_low - aim / room_high)
        step_low = aim / room_low - push_low - push_low / room_low * step
        step_high = aim / room_high - push_high + push_high / room_high * step
        values = np.concatenate([room_low, room_high, push_low, push_high])
        changes = np.concatenate([step, -step, step_low, step_high])
        shrinking = changes < 0
        size = min(1.0, 0.95 * np.min(-values[shrinking] / changes[shrinking], initial=np.inf))
        x, push_low, push_high = x + size * step, push_low + size * step_low, push_high + size * step_high
    return x
