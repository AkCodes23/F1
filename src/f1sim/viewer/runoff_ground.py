"""Gravel and asphalt beside the road, where data/runoff has them, as one mesh that lies on the ground. Pure numpy.

Grass is the ground itself. How much of the data is mapped and how much an estimate: data/runoff/SOURCE.md. The bands end
at the barriers of the picture (trackside.py), which stand where the data puts them.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from f1sim.track.mesh import MeshData
from f1sim.track.runoff import LEFT, NAMES, RIGHT, load_runoff

from .shapes import EMPTY, at, merge, quads

COLOURS = {"asphalt": (0.46, 0.46, 0.48), "gravel": (0.86, 0.77, 0.60)}   # before the texture darkens them
LIFT_M = 0.03            # above the ground, whose edge lies 4 cm below the road's
STEPS_M = (4.0, 14.0)    # the ground bends here (terrain.VERGES), so the bands do too
LEAST_M = 0.4            # a narrower piece is not drawn
PROBE_M = 0.5            # steps in which the room beside the road is measured
MOST_LIFT_M = 0.5        # of a piece out of which the ground would stick
SKIRT_M = 0.5            # how far the sides of a piece reach into the ground
ASTRAY_M = 0.5           # a point this much nearer to the road than it was placed lies beside another piece of it

# Places in a quad where it is compared with the pits, as shares of its corners: those, the middle of each edge, the middle
# of each of its two triangles, and its own
INSIDE = np.vstack([np.eye(4), (np.eye(4) + np.roll(np.eye(4), 1, axis=1)) / 2, np.array([(1, 1, 1, 0), (1, 0, 1, 1)]) / 3,
                    np.full((1, 4), 0.25)])


def runoff_ground(track, reach: float, area, paint=None, barrier=None) -> MeshData:
    """On flat ground. `reach`: where the bands end at the latest, in m beyond the road. `paint`: colour of the asphalt.
    `barrier`: (n, 2) where they end at each station, LEFT and RIGHT, if nearer than `reach`."""
    beside = load_runoff(track)
    if beside is None:
        return EMPTY
    colours = {**COLOURS, "asphalt": paint or COLOURS["asphalt"]}
    parts = []
    for side, edge, out in ((LEFT, track.left, track.normal), (RIGHT, track.right, -track.normal)):
        until = np.minimum(beside.until[:, side], _room(track, edge, out, reach)[:, None])
        if barrier is not None:
            until = np.minimum(until, barrier[:, side, None])
        start = np.column_stack([np.zeros(len(until)), until[:, :-1]])
        for band in range(until.shape[1]):
            for name, rgb in colours.items():
                here = (beside.surface[:, side, band] == NAMES.index(name)) & (until[:, band] - start[:, band] > LEAST_M)
                for low, high in zip((0.0, *STEPS_M), (*STEPS_M, np.inf)):
                    inner, outer = (np.clip(a, low, high) for a in (start[:, band], until[:, band]))
                    parts.append(_strip(track, edge, out, inner, outer, here & (outer > inner), area, rgb))
    return merge(parts)


def settled(mesh: MeshData, height) -> MeshData:
    """The same pieces, each lifted as far as the ground (`height` of (N, 2) points) would stick out of it: on a slope the
    two are not split into the same triangles."""
    vertices = mesh.vertices.reshape(-1, 4, 3)
    spots = np.einsum("kc,ncx->nkx", INSIDE, vertices)
    sunk = height(spots[:, :, [0, 2]].reshape(-1, 2)).reshape(spots.shape[:2]) - spots[:, :, 1]
    lift = np.clip(sunk.max(axis=1) + LIFT_M, 0, MOST_LIFT_M)
    return MeshData((vertices + [0, 1, 0] * lift[:, None, None]).reshape(-1, 3), mesh.triangles, mesh.colors)


def skirted(mesh: MeshData) -> MeshData:
    """The same pieces with their sides down into the ground, so that no grass shows between two that lie at different
    heights."""
    top = mesh.vertices.reshape(-1, 4, 3)
    after = np.roll(top, -1, axis=1)
    sides = np.stack([top, after, after - [0, SKIRT_M, 0], top - [0, SKIRT_M, 0]], axis=2).reshape(-1, 4, 3)
    return merge([mesh, quads(sides, np.repeat(mesh.colors[::4, :3], 4, axis=0))])


def _room(track, edge, out, reach: float) -> np.ndarray:
    """Per station: how far one gets from the road before another piece of it is nearer, at most `reach`."""
    steps = np.append(np.arange(PROBE_M, reach, PROBE_M), reach)
    spots = edge[:, None] + out[:, None] * steps[None, :, None]
    astray = _beyond(track, spots.reshape(-1, 2)).reshape(len(edge), -1) < steps - ASTRAY_M
    first = np.where(astray.any(axis=1), astray.argmax(axis=1), len(steps))
    return np.append(0.0, steps)[first]


def _strip(track, edge, out, inner, outer, here, area, rgb) -> MeshData:
    """One quad from each station to the next. Where the band ends at the next one it keeps its width until there."""
    n = np.arange(len(edge))
    after = np.roll(n, -1)
    same = np.where(here[after], after, n)
    corners = np.stack([edge + out * inner[:, None], edge + out * outer[:, None],
                        edge[after] + out[after] * outer[same][:, None], edge[after] + out[after] * inner[same][:, None]], axis=1)
    corners = corners[here]
    if not len(corners):
        return EMPTY
    keep = _clear(track, corners, np.column_stack([inner, outer, outer[same], inner[same]])[here])
    if area is not None:
        samples = np.einsum("kc,ncx->nkx", INSIDE, corners)
        keep &= ~area.covers(samples.reshape(-1, 2), inner=0.2).reshape(len(corners), -1).any(axis=1)
    corners = corners[keep]
    return quads(at(corners.reshape(-1, 2), LIFT_M).reshape(-1, 4, 3), rgb)


def _clear(track, corners, offsets) -> np.ndarray:
    """Not on or beside another piece of road, and not folded over on the inside of a tight bend."""
    return (_beyond(track, corners.reshape(-1, 2)).reshape(-1, 4) > offsets - 2 * ASTRAY_M).all(axis=1)


def _beyond(track, points) -> np.ndarray:
    """Metres from each point to the nearest edge of the road."""
    distance, i = cKDTree(track.centre).query(points)
    lateral = ((points - track.centre[i]) * track.normal[i]).sum(axis=1)
    return distance - np.where(lateral > 0, track.w_left[i], track.w_right[i])
