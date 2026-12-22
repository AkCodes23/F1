"""The kerbs of data/runoff/kerbs.json as a mesh: the same profiles the wheels drive over. Pure numpy.

Every stretch between two points of a profile is one quad from each station to the next. A negative kerb lies below the road,
but the ground beside it is flat, so it is drawn no deeper than the paint above that ground allows (DEEPEST_M).
"""
from __future__ import annotations

import numpy as np

from .kerbs import Kerbs, kerb_types
from .model import Track
from .runoff import LEFT, RIGHT

RED, WHITE, SAUSAGE = (0.80, 0.10, 0.10, 1.0), (0.93, 0.93, 0.93, 1.0), (0.93, 0.62, 0.05, 1.0)
BLOCK_M = 4.0
SAUSAGE_FROM_M = 1.0      # what is raised beyond this is the yellow part
DEEPEST_M = -0.03


def kerb_quads(track: Track, kerbs: Kerbs, heights, lift: float) -> tuple[np.ndarray, np.ndarray]:
    """((quads, 4, 3) corners, (quads, 4) colours). `heights`: (left, right) edge of the road, per station."""
    types, corners, colours = kerb_types(), [np.empty((0, 4, 3))], [np.empty((0, 4))]
    blocks = np.where((track.s // BLOCK_M % 2 == 0)[:, None], RED, WHITE)
    for side, edge, out in ((LEFT, track.left, track.normal), (RIGHT, track.right, -track.normal)):
        for number in np.unique(kerbs.kind[:, side]):
            here = np.flatnonzero(kerbs.kind[:, side] == number)
            after = (here + 1) % len(track.s)
            size = np.where(kerbs.kind[:, side] == number, kerbs.size[:, side], 0.0)
            yellow, profile = types.colours[number] == "sausage", types.profiles[number]
            for (near, low), (far, high) in zip(profile[:-1], profile[1:]):
                if yellow and low == high == 0:
                    continue      # bare ground between the kerb and the sausage
                point = lambda k, m, up: np.column_stack([
                    edge[k, 0] + out[k, 0] * m, heights[side][k] + lift + np.maximum(up * size[k], DEEPEST_M), edge[k, 1] + out[k, 1] * m])
                corners.append(np.stack([point(here, near, low), point(here, far, high), point(after, far, high), point(after, near, low)], axis=1))
                raised = yellow and near >= SAUSAGE_FROM_M and max(low, high) > 0
                colours.append(np.tile(SAUSAGE, (len(here), 1)) if raised else blocks[here])
    return np.concatenate(corners), np.concatenate(colours)
