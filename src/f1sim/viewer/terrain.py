"""The ground around a circuit: one mesh that meets the road's edges and follows its hills. Pure numpy.

Only the road's own height is known. Away from it the ground is a smooth guess that levels out.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree

from f1sim.track.mesh import BRIDGE_RAMP_M, MeshData, find_crossings, visual_height

VERGES = ((4.0, 2), (14.0, 2), (26.0, 4), (45.0, 6))  # (metres from the road's edge, every n-th station)
FINE_STEP_M, FINE_MARGIN_M, FINE_CLEAR_M = 50.0, 700.0, 60.0
COARSE_STEP_M, REACH_M = 600.0, 4500.0
EDGE_DROP_M, UNDER_ROAD_M = 0.04, 0.8   # below the asphalt, so that the two never flicker
NEIGHBOURS, POWER = 40, 3.0             # inverse-distance blend of road heights
LEVEL_OUT_M = 500.0                     # distance over which the ground returns to the mean height
MOWN_M, BAND_M, BAND_SHADE = 14.0, 12.0, 0.86
FAR_SHADE = 0.93


def drawn_height(road) -> tuple[np.ndarray, np.ndarray]:
    """(height of the road, its height above the ground under it), per station. The second is for bridges."""
    track = road.track
    if not road.height.any():
        lift = visual_height(track)
        return lift, lift
    lift = np.zeros(len(track.s))
    for a, b in find_crossings(track):
        h = np.interp([a, b], track.s, road.height)
        upper = (a, b)[int(h.argmax())]
        away = np.abs((track.s - upper + track.length / 2) % track.length - track.length / 2)
        lift = np.maximum(lift, np.ptp(h) * 0.5 * (1 + np.cos(np.pi * np.clip(away / BRIDGE_RAMP_M, 0, 1))))
    return road.height, lift


class Terrain:
    def __init__(self, road, grass, pavement=None):
        """`pavement`: colour of the strip beside the road on street circuits; mown grass otherwise."""
        track = road.track
        height, lift = drawn_height(road)
        self._ground = height - lift
        self.mean = float(self._ground.mean())
        self._tree = cKDTree(track.centre)
        self._half = np.maximum(track.w_left, track.w_right)
        tilt = np.tan(road.bank)
        known = [(track.left, self._ground + track.w_left * tilt - EDGE_DROP_M),
                 (track.right, self._ground - track.w_right * tilt - EDGE_DROP_M),
                 (track.centre[::2], (self._ground - UNDER_ROAD_M)[::2])]
        free = [edge[::every] + out[::every] * d for d, every in VERGES
                for edge, out in ((track.left, track.normal), (track.right, -track.normal))]
        free = [p[self._gap(p) > 0.8 * d] for p, d in zip(free, np.repeat([d for d, _ in VERGES], 2))]
        free = np.vstack(free + [self._grid(track)])
        points = np.vstack([p for p, _ in known] + [free])
        heights = np.concatenate([h for _, h in known] + [self._blend(free)])
        mesh = Delaunay(points)
        self.at = LinearNDInterpolator(mesh, heights, fill_value=self.mean)
        self.mesh = MeshData(np.column_stack([points[:, 0], heights, points[:, 1]]), mesh.simplices,
                             self._colours(track, points, grass, pavement))

    def raised(self, mesh: MeshData, foot=None) -> MeshData:
        """The same mesh, built on flat ground, standing on this ground instead.

        `foot`: where each vertex's object stands, for things that must stay upright. Their lowest vertices
        still follow the ground, so nothing floats.
        """
        if not len(mesh.vertices):
            return mesh
        vertices = mesh.vertices.copy()
        lift = self.at(vertices[:, [0, 2]])
        if foot is not None:
            lift = np.where(vertices[:, 1] > 0, self.at(foot), lift)
        vertices[:, 1] += lift
        return MeshData(vertices, mesh.triangles, mesh.colors)

    def _gap(self, points) -> np.ndarray:
        distance, i = self._tree.query(points)
        return distance - self._half[i]

    def _grid(self, track) -> np.ndarray:
        low, high = track.centre.min(axis=0), track.centre.max(axis=0)

        def lattice(margin, step):
            x, y = np.meshgrid(*[np.arange(a - margin, b + margin + step, step) for a, b in zip(low, high)])
            return np.column_stack([x.ravel(), y.ravel()])

        fine, coarse = lattice(FINE_MARGIN_M, FINE_STEP_M), lattice(REACH_M, COARSE_STEP_M)
        outside = ((coarse < low - FINE_MARGIN_M - 100) | (coarse > high + FINE_MARGIN_M + 100)).any(axis=1)
        return np.vstack([fine[self._gap(fine) > FINE_CLEAR_M], coarse[outside]])

    def _blend(self, points) -> np.ndarray:
        distance, i = self._tree.query(points, k=NEIGHBOURS)
        weight = 1 / np.maximum(distance, 1.0) ** POWER
        near = (weight * self._ground[i]).sum(axis=1) / weight.sum(axis=1)
        return self.mean + (near - self.mean) * np.exp(-(distance[:, 0] / LEVEL_OUT_M) ** 2)

    def _colours(self, track, points, grass, pavement) -> np.ndarray:
        distance, i = self._tree.query(points)
        beside = distance - self._half[i] < MOWN_M + 0.5
        band = np.where((track.s[i] // BAND_M).astype(int) % 2, 1.0, BAND_SHADE)[:, None]
        strip = np.array(grass) * band if pavement is None else np.tile(pavement, (len(points), 1))
        return np.column_stack([np.where(beside[:, None], strip, np.array(grass) * FAR_SHADE), np.ones(len(points))])
