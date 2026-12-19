"""Headless 2D track model. No viewer dependency: the RL environment imports this directly.

Conventions: metres; s = arc length from the start line in the driving direction;
lateral offset is positive to the LEFT of the driving direction.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.interpolate import CubicSpline

SPACING_M = 2.0            # resampled station spacing
SEARCH_WINDOW_M = 40.0     # first search distance either side of the hint
MIN_EDGE_ADVANCE = 0.05    # boundary must advance at least this fraction of the centreline step
WIDTH_SHRINK = 0.97
MAX_SHRINK_PASSES = 200


@dataclass(frozen=True)
class Projection:
    s: float          # arc length of the closest centreline point
    lateral: float    # signed offset, left positive
    on_track: bool    # the point itself (e.g. car centre) is between the boundaries


@dataclass(frozen=True, eq=False)  # identity equality: array fields cannot be compared or hashed
class Track:
    """A closed circuit sampled at near-uniform stations. Build with `from_centreline`."""

    name: str
    centre: np.ndarray     # (N, 2)
    tangent: np.ndarray    # (N, 2) unit driving direction
    curvature: np.ndarray  # (N,) 1/m, positive = left turn
    w_right: np.ndarray    # (N,)
    w_left: np.ndarray     # (N,)
    s: np.ndarray          # (N,) arc length at each station
    length: float

    @classmethod
    def from_centreline(cls, name, points, w_right, w_left, spacing=SPACING_M) -> "Track":
        points, w_right, w_left = (np.asarray(a, dtype=float) for a in (points, w_right, w_left))
        _validate(name, points, w_right, w_left)
        spline, knots = _periodic_spline(points)
        n = int(round(knots[-1] / spacing))
        u = np.linspace(0.0, knots[-1], n, endpoint=False)
        centre, d1, d2 = spline(u), spline(u, 1), spline(u, 2)
        speed = np.hypot(d1[:, 0], d1[:, 1])
        tangent = d1 / speed[:, None]
        curvature = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / speed**3
        seg = np.hypot(*(np.roll(centre, -1, axis=0) - centre).T)
        normal = _left_normal(tangent)
        right = _unfolded_width(centre, tangent, -normal, np.interp(u, knots, np.append(w_right, w_right[0])))
        left = _unfolded_width(centre, tangent, normal, np.interp(u, knots, np.append(w_left, w_left[0])))
        s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        arrays = (centre, tangent, curvature, right, left, s)
        for a in arrays:
            a.setflags(write=False)
        return cls(name, *arrays, length=float(seg.sum()))

    @cached_property
    def normal(self) -> np.ndarray:
        return _left_normal(self.tangent)

    @cached_property
    def left(self) -> np.ndarray:
        return self.centre + self.normal * self.w_left[:, None]

    @cached_property
    def right(self) -> np.ndarray:
        return self.centre - self.normal * self.w_right[:, None]

    def wrap_delta(self, ds: float) -> float:
        """Shortest signed distance along the lap, in [-length/2, length/2)."""
        half = self.length / 2
        return (ds + half) % self.length - half

    def widths_at(self, s: float) -> tuple[float, float]:
        """(right, left) half-widths at arc length s."""
        i, j, f = self._station(s)
        return (float(self.w_right[i] + f * (self.w_right[j] - self.w_right[i])),
                float(self.w_left[i] + f * (self.w_left[j] - self.w_left[i])))

    def pose_at(self, s: float, lateral: float = 0.0) -> tuple[float, float, float]:
        """World (x, y, heading in radians) at arc length s and lateral offset."""
        i, j, f = self._station(s)
        c = self.centre[i] + f * (self.centre[j] - self.centre[i])
        t = self.tangent[i] + f * (self.tangent[j] - self.tangent[i])
        t = t / np.hypot(t[0], t[1])
        return (float(c[0] - t[1] * lateral), float(c[1] + t[0] * lateral),
                float(np.arctan2(t[1], t[0])))

    def project(self, x: float, y: float, hint_s: float | None = None) -> Projection:
        """Closest centreline point to (x, y).

        Pass the car's previous s as `hint_s` while driving. Besides being faster, it keeps
        the car on its own road where the circuit crosses or runs alongside itself (Suzuka).
        Without a hint the whole lap is searched, which is only right after a reset.
        """
        n = len(self.s)
        if hint_s is None:
            return self._closest(x, y, np.arange(n))[0]
        middle = self._station(hint_s)[0]
        reach = int(np.ceil(SEARCH_WINDOW_M * n / self.length))
        while 2 * reach + 1 < n:
            found, k = self._closest(x, y, np.arange(middle - reach, middle + reach + 1) % n)
            if 0 < k < 2 * reach:
                return found
            reach *= 2  # best match on the window's edge: the car moved further than expected
        return self._closest(x, y, np.arange(n))[0]

    def _closest(self, x: float, y: float, idx: np.ndarray) -> tuple[Projection, int]:
        """Projection onto the segments starting at stations `idx`, and which of them won."""
        a = self.centre[idx]
        seg = self.centre[(idx + 1) % len(self.s)] - a
        rel = np.array([x, y]) - a
        seg_sq = np.einsum("ij,ij->i", seg, seg)
        f = np.clip(np.einsum("ij,ij->i", rel, seg) / seg_sq, 0.0, 1.0)
        miss = rel - f[:, None] * seg
        k = int(np.argmin(np.einsum("ij,ij->i", miss, miss)))
        side = seg[k, 0] * rel[k, 1] - seg[k, 1] * rel[k, 0]
        lateral = float(np.copysign(np.hypot(*miss[k]), side))
        s = float((self.s[idx[k]] + f[k] * np.sqrt(seg_sq[k])) % self.length)
        right, left = self.widths_at(s)
        return Projection(s, lateral, -right <= lateral <= left), k

    def _station(self, s: float) -> tuple[int, int, float]:
        s = s % self.length
        i = int(np.searchsorted(self.s, s, side="right")) - 1
        j = (i + 1) % len(self.s)
        end = self.s[j] if j else self.length
        return i, j, float((s - self.s[i]) / (end - self.s[i]))


def _validate(name, points, w_right, w_left) -> None:
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
        raise ValueError(f"{name}: centreline must be an (N>=4, 2) array, got {points.shape}")
    if w_right.shape != (len(points),) or w_left.shape != (len(points),):
        raise ValueError(f"{name}: need one left and one right width per centreline point")
    if not all(np.isfinite(a).all() for a in (points, w_right, w_left)):
        raise ValueError(f"{name}: centreline or widths contain NaN/inf")
    if (w_right <= 0).any() or (w_left <= 0).any():
        raise ValueError(f"{name}: track widths must be positive")
    if (np.hypot(*(np.roll(points, -1, axis=0) - points).T) == 0).any():
        raise ValueError(f"{name}: repeated consecutive centreline points")


def _periodic_spline(points):
    closed = np.vstack([points, points[:1]])
    knots = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
    return CubicSpline(knots, closed, bc_type="periodic"), knots


def _left_normal(tangent: np.ndarray) -> np.ndarray:
    return np.column_stack([-tangent[:, 1], tangent[:, 0]])


def _unfolded_width(centre, tangent, outward, width) -> np.ndarray:
    """Trim width only where the offset edge would run backwards (inside of tight corners)."""
    width = width.copy()
    advance = np.einsum("ij,ij->i", np.roll(centre, -1, axis=0) - centre, tangent)
    for _ in range(MAX_SHRINK_PASSES):
        edge = centre + outward * width[:, None]
        step = np.roll(edge, -1, axis=0) - edge
        bad = np.einsum("ij,ij->i", step, tangent) < MIN_EDGE_ADVANCE * advance
        if not bad.any():
            return width
        width = np.where(bad | np.roll(bad, 1), width * WIDTH_SHRINK, width)
    raise ValueError("track boundary folds over itself and could not be repaired")
