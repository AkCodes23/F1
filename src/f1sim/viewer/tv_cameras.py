"""Television: cameras on towers behind the barriers of a circuit, each for its own stretch of road, and a helicopter.

The places are chosen, not known: outside bends and beside straights, high enough to look over the catch fence, and where
no tree, house or stand hides much of the stretch [E]. The one that films a car follows it with a soft hand, zooms, and
hands over to the next when the car leaves its stretch. No graphics library here.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .cameras import FAR_NEAR_M, Shot

STRETCH_M = (130.0, 330.0)         # of road that one camera films: in bends, and on straights
HIGH_M = (5.4, 7.5, 9.5)           # of the lens above the road, over a fence of 4 m
BEHIND_M = (1.2, 4.0, 9.0)         # from the barrier's face to the tower
LONGEST_M = 60.0                   # further off the road than this no tower stands
SEEN_ABOVE_M = 0.6                 # what has to be in sight: the middle of a car
CAR_SHARE, FOV = 0.21, (3.5, 58.0) # how much of the picture's width a car takes, and the zoom's limits (degrees across)
CAR_LONG_M = 5.6
LEAD_M = 2.0                       # the picture has more room in front of the car than behind it
PAN_S, ZOOM_S, SPEED_S = 0.18, 0.55, 0.35         # how softly a camera follows [E]
LOST = 3.2                         # the picture is at least this many times as wide as the car is away from its middle
FAR_OFF = 14.0                     # degrees that a car may at most be away from where the camera aims
STAY_M = 12.0                      # a camera keeps a car this much longer than its stretch, so that two do not flicker
CELL_M = 3.0                       # of the map of what hides a car

HELI_OUT_M, HELI_UP_M, HELI_FOV, HELI_TURN = 66.0, 52.0, 32.0, 0.035   # rad/s, how slowly it circles the car
HELI_S = 0.8


class Hiding:
    """How high everything stands, on a grid; for whether one place sees another."""

    def __init__(self, meshes, low, high):
        self.low = np.asarray(low, float)
        self.top = np.full(tuple(np.ceil((np.asarray(high) - low) / CELL_M).astype(int) + 1), -np.inf)
        for vertices, triangles in meshes:
            self._add(np.asarray(vertices, float), np.asarray(triangles, int))

    def _add(self, vertices, triangles) -> None:
        a, b, c = (vertices[triangles[:, k]] for k in range(3))
        size = np.maximum.reduce([np.ptp([p[:, k] for p in (a, b, c)], axis=0) for k in (0, 2)])
        steps = np.ceil(size / (CELL_M * 0.7)).astype(int).clip(1, 40)
        for n in np.unique(steps):
            mine = steps == n
            u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
            u, v = u[u + v <= 1 + 1e-9], v[u + v <= 1 + 1e-9]
            spots = (a[mine] + u[:, None, None] * (b[mine] - a[mine]) + v[:, None, None] * (c[mine] - a[mine])).reshape(-1, 3)
            cell = ((spots[:, [0, 2]] - self.low) / CELL_M).astype(int)
            inside = (cell >= 0).all(axis=1) & (cell < self.top.shape).all(axis=1)
            np.maximum.at(self.top, tuple(cell[inside].T), spots[inside, 1])

    def height(self, points: np.ndarray) -> np.ndarray:
        """Of what stands at points (N, 2); -inf where nothing does."""
        cell = ((points - self.low) / CELL_M).astype(int).clip(0, np.array(self.top.shape) - 1)
        return self.top[tuple(cell.T)]

    def sees(self, eye: np.ndarray, targets: np.ndarray, spare: float = 6.0) -> np.ndarray:
        """Whether each of `targets` (N, 3), as (x, up, y), is in sight from `eye`. Things within `spare` metres of either end
        do not count: the eye's own barrier and the car's own road."""
        way = targets - eye
        long = np.hypot(way[:, 0], way[:, 2])
        t = np.linspace(0, 1, max(int(long.max() / CELL_M) + 2, 4))
        on = eye + t[None, :, None] * way[:, None]
        cell = ((on[..., [0, 2]] - self.low) / CELL_M).astype(int).clip(0, np.array(self.top.shape) - 1)
        counts = (t * long[:, None] > spare) & ((1 - t) * long[:, None] > spare)
        return ~((self.top[cell[..., 0], cell[..., 1]] > on[..., 1]) & counts).any(axis=1)


class Tower(NamedTuple):
    place: tuple[float, float, float]   # x, up, y
    start: float                        # m along the lap where its stretch begins
    length: float
    seen: float                         # share of the stretch that it sees


class TvCameras:
    def __init__(self, track, height: np.ndarray, away: np.ndarray, hiding: Hiding | None = None, taken=None):
        """`away`: (n, 2) metres from the road's edge to the barrier, left and right. `taken`: whether (N, 2) points are not
        free for a tower, such as in the pits."""
        self.track, self.length = track, track.length
        self._height, self._away, self._hiding, self._taken = height, away, hiding, taken
        self.towers = [self._best(start, long) for start, long in self._stretches()]
        self._starts = np.array([t.start for t in self.towers])

    def _stretches(self) -> list[tuple[float, float]]:
        """Short ones where the road bends, long ones on straights, all round the lap."""
        track = self.track
        bend = np.convolve(np.tile(np.abs(track.curvature), 3), np.ones(31) / 31, mode="same")[len(track.s):2 * len(track.s)]
        wanted = STRETCH_M[1] - (STRETCH_M[1] - STRETCH_M[0]) * np.clip(bend / 0.008, 0, 1)
        share = np.cumsum((track.length / len(track.s)) / wanted)
        count = max(3, round(share[-1]))
        starts = np.interp(np.arange(count) / count * share[-1], np.append(0.0, share), np.append(track.s, track.length))
        return [(float(a), float(b - a)) for a, b in zip(starts, np.append(starts[1:], track.length))]

    def _best(self, start: float, long: float) -> Tower:
        """The place that sees most of this stretch, near the road and outside the bend."""
        track, n = self.track, len(self.track.s)
        film = (start + np.linspace(0, 1, 13) * long) % track.length
        targets = self._over_road(film, SEEN_ABOVE_M)
        best, best_score = None, -np.inf
        for share in (0.35, 0.55, 0.75, 0.95, 0.15):
            i = int((start + share * long) % track.length / track.length * n) % n
            turn = float(np.interp(track.s[i], track.s, track.curvature))
            for side, edge, out in ((0, track.left, track.normal), (1, track.right, -track.normal)):
                outside = -turn if side == 0 else turn
                for behind, up in zip(BEHIND_M, HIGH_M):
                    off = self._away[i, side] + behind
                    spot = edge[i] + out[i] * off
                    if off > LONGEST_M or self._on_something(spot[None]):
                        continue
                    eye = np.array([spot[0], self._height[i] + up, spot[1]])
                    seen = 1.0 if self._hiding is None else float(self._hiding.sees(eye, targets).mean())
                    score = 3.0 * seen + 0.35 * np.sign(outside) * min(abs(turn) / 0.004, 1) - 0.012 * off - 0.3 * abs(share - 0.55)
                    if score > best_score:
                        best, best_score = Tower(tuple(map(float, eye)), start, long, seen), score
        return best or self._over_the_road(start, long)

    def _over_the_road(self, start: float, long: float) -> Tower:
        """Where nothing else is free: from a bridge above the road's edge."""
        x, up, y = self._over_road(np.array([(start + long) % self.length]), 11.0)[0]
        return Tower((float(x), float(up), float(y)), start, long, 1.0)

    def _on_something(self, spot) -> bool:
        track = self.track
        d = np.hypot(*(track.centre - spot[0]).T)
        i = int(d.argmin())
        if d[i] < max(track.w_left[i], track.w_right[i]) + 1.5:        # on another piece of road
            return True
        return bool(self._taken is not None and self._taken(spot)[0])

    def _over_road(self, s, up: float) -> np.ndarray:
        track = self.track
        x, y = (np.interp(s, track.s, track.centre[:, k], period=track.length) for k in (0, 1))
        return np.column_stack([x, np.interp(s, track.s, self._height, period=track.length) + up, y])

    def at(self, s: float, now: int | None = None) -> int:
        """Which camera films a car at `s`; `now` keeps it for a little longer."""
        k = int(np.searchsorted(self._starts, s % self.length, side="right") - 1)
        if now is not None and now != k:
            t = self.towers[now]
            beyond = (s - t.start - t.length + self.length / 2) % self.length - self.length / 2
            if 0 <= beyond < STAY_M:
                return now
        return k


class Follower:
    """A place that follows another softly, without falling behind one that moves evenly."""

    def __init__(self, soft_s: float, jump_m: float):
        self.at, self._last, self._speed, self._soft, self._jump = None, None, np.zeros(3), soft_s, jump_m

    def forget(self) -> None:
        self.at = None

    def go(self, target: np.ndarray, dt: float) -> np.ndarray:
        if self.at is None or np.linalg.norm(target - self.at) > self._jump:
            self.at, self._last, self._speed = target.copy(), target.copy(), np.zeros(3)
            self._new = True
        elif dt > 0:
            speed = (target - self._last) / dt
            self._speed = speed if self._new else self._speed + (speed - self._speed) * (1 - np.exp(-dt / SPEED_S))
            self._new = False
            expected = self.at + self._speed * dt
            self.at = expected + (target - expected) * (1 - np.exp(-dt / self._soft))
            self._last = target.copy()
        return self.at


class Operator:
    """The person behind the cameras: one car at a time, softly."""

    def __init__(self, cameras: TvCameras):
        self.cameras, self.camera, self._aim, self._fov = cameras, None, Follower(PAN_S, 40.0), FOV[1]

    def cut(self) -> None:
        self.camera = None
        self._aim.forget()

    def film(self, pose, s: float, dt: float, aspect: float = 16 / 9) -> Shot:
        """`pose`: x, y, height, heading, climb, lean of the car."""
        x, y, height, heading = pose[:4]
        camera = self.cameras.at(s, self.camera)
        eye = np.array(self.cameras.towers[camera].place)
        target = np.array([x + LEAD_M * np.cos(heading), height + 0.55, y + LEAD_M * np.sin(heading)])
        far = np.linalg.norm(target - eye)
        across = abs((np.cos(heading) * (eye[2] - y) - np.sin(heading) * (eye[0] - x)) / max(far, 1.0))    # 1 seen from the side, 0 head-on
        wide = 2.0 + (CAR_LONG_M - 2.0) * across
        fov = np.clip(2 * np.degrees(np.arctan2(wide / CAR_SHARE / 2, far)), *FOV)
        self._fov = fov if camera != self.camera else self._fov + (fov - self._fov) * (1 - np.exp(-dt / ZOOM_S))
        self.camera, aim, car = camera, self._aim.go(target, dt), np.array([x, height + 0.4, y])
        lost = _between(aim - eye, car - eye)
        if lost > FAR_OFF:             # right below the camera: the hand has to be quicker
            aim = self._aim.at = aim + (target - aim) * (1 - FAR_OFF / lost)
            lost = _between(aim - eye, car - eye)
        self._fov = min(max(self._fov, fov * 0.8, LOST * lost), FOV[1])     # whoever is losing the car zooms out at once
        return looking(eye, aim, float(self._fov))


class Helicopter:
    def __init__(self):
        self._turn, self._middle = 0.6, Follower(HELI_S, 150.0)

    def cut(self) -> None:
        self._middle.forget()

    def film(self, pose, dt: float) -> Shot:
        """It circles the car slowly and looks at the road ahead of it."""
        x, y, height, heading = pose[:4]
        ahead = np.array([np.cos(heading), 0.0, np.sin(heading)])
        car = np.array([x, height, y])
        middle = self._middle.go(car, dt)
        self._turn = (self._turn + HELI_TURN * dt) % (2 * np.pi)
        eye = middle + (HELI_OUT_M * np.cos(self._turn), HELI_UP_M, HELI_OUT_M * np.sin(self._turn))
        return looking(eye, 0.5 * (car + middle) + 6.0 * ahead, HELI_FOV)


def _between(a, b) -> float:
    """Degrees between two directions."""
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def looking(eye, target, fov: float) -> Shot:
    to = np.asarray(target) - eye
    flat = np.hypot(to[0], to[2])
    return Shot(tuple(map(float, eye)), (float(np.degrees(np.arctan2(-to[1], flat))), float(np.degrees(np.arctan2(to[0], to[2]))), 0.0),
                fov, FAR_NEAR_M)
