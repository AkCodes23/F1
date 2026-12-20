"""Where points lie beside the stretch of road that a pit lane accompanies, and ground that stays under its asphalt."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from f1sim.track.model import Track

MARGIN_M = 250.0   # road before and after the lane that counts too
REACH_M, STEP_M = 40.0, 0.5
CLEARANCE_M, PASSES = 0.03, 6
ELSEWHERE_M = 150.0        # road this much further on or back is another part of the circuit, not the road beside the lane
ROOM_M = 1.2               # from a building to any road
FINE = 12                  # steps along each side of a triangle: some of the asphalt's are 10 m wide
SAMPLES = np.array([(a, b, FINE - a - b) for a in range(FINE + 1) for b in range(FINE + 1 - a)]) / FINE  # places in it


def free_depth(track: Track, fronts: np.ndarray, out: np.ndarray, most: float, least: float) -> float:
    """How deep a building with these front points can be, `out` from them, before it comes near any road."""
    depths = np.arange(0.5, most + 0.25, 0.5)
    spots = fronts[:, None] + out[:, None] * depths[None, :, None]
    distance, i = cKDTree(track.centre).query(spots)
    tight = (distance < np.maximum(track.w_left, track.w_right)[i] + ROOM_M).any(axis=0)
    return float(max(least, depths[tight.argmax()] - 0.5)) if tight.any() else most


def sink(mesh, height: np.ndarray, fixed: np.ndarray, asphalt) -> np.ndarray:
    """Heights of the ground (a Delaunay `mesh`), lowered where they come through the `asphalt`.

    `fixed`: vertices that must stay, because the road is joined to them. What only these hold up remains.
    """
    spots = np.einsum("kc,tcx->tkx", SAMPLES, asphalt.vertices[asphalt.triangles]).reshape(-1, 3)
    simplex = mesh.find_simplex(spots[:, [0, 2]])
    spots, simplex = spots[simplex >= 0], simplex[simplex >= 0]
    turn = mesh.transform[simplex]
    share = np.einsum("nij,nj->ni", turn[:, :2], spots[:, [0, 2]] - turn[:, 2])
    share = np.column_stack([share, 1 - share.sum(axis=1)])
    corners = mesh.simplices[simplex]
    height, good = height.copy(), np.isfinite(share).all(axis=1)
    share, corners, level = share[good], corners[good], spots[good, 1]
    for _ in range(PASSES):
        above = (height[corners] * share).sum(axis=1) - level + CLEARANCE_M
        wrong = above > 0
        if not wrong.any():
            break
        free = ~fixed[corners[wrong]] & (share[wrong] > 1e-6)
        weight = np.maximum((share[wrong] * free).sum(axis=1), 0.2)
        lower = np.zeros(len(height))
        np.maximum.at(lower, corners[wrong], (above[wrong] / weight)[:, None] * free)
        height -= lower
    return height


class BesideRoad:
    """Only this stretch counts, so that another part of the circuit behind the pits is not taken for the road beside them."""

    def __init__(self, track: Track, road_s: np.ndarray):
        self._track = track
        first = road_s[0] - MARGIN_M
        ahead = (track.s - first) % track.length
        inside = ahead < (road_s[-1] - first) % track.length + MARGIN_M
        self.window = np.flatnonzero(inside)
        self._tree = cKDTree(track.centre[self.window])

    def place(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(s, lateral, metres beyond the road's edge, negative on the road)."""
        track = self._track
        i = self.window[self._tree.query(points)[1]]
        away = points - track.centre[i]
        s = track.s[i] + (away * track.tangent[i]).sum(axis=1)
        lateral = (away * track.normal[i]).sum(axis=1)
        right, left = (np.interp(s, track.s, w, period=track.length) for w in (track.w_right, track.w_left))
        return s % track.length, lateral, np.where(lateral > 0, lateral - left, -lateral - right)

    def reach(self, points: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """Metres in this direction to the road's edge, inf if it is further than REACH_M. Negative: how far to leave the road."""
        steps = np.arange(0.0, REACH_M, STEP_M)
        spots = points[:, None] + direction[:, None] * steps[None, :, None]
        beyond = self.place(spots.reshape(-1, 2))[2].reshape(len(points), -1)
        on_road = beyond[:, 0] < 0
        changed = (beyond < 0) != on_road[:, None]
        k = np.maximum(changed.argmax(axis=1), 1)
        row = np.arange(len(points))
        a, b = beyond[row, k - 1], beyond[row, k]
        found = np.where(changed.any(axis=1), steps[k - 1] + STEP_M * a / np.where(a == b, 1.0, a - b), np.inf)
        return np.where(on_road, -found, found)

    def elsewhere(self, points: np.ndarray, direction: np.ndarray, gap: np.ndarray, road_s: np.ndarray) -> np.ndarray:
        """Whether the road at this distance is another part of the circuit than the one at `road_s`."""
        length = self._track.length
        found = self.place(points + direction * np.where(np.isfinite(gap), gap, 0.0)[:, None])[0]
        return np.isfinite(gap) & (np.abs((found - road_s + length / 2) % length - length / 2) > ELSEWHERE_M)
