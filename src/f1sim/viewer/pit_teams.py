"""Whose garage is whose: the colours of every box and the sign over its door. Pure numpy."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from f1sim.track.mesh import MeshData

from . import decal_sheet
from .liveries import LIVERIES, Livery, badges
from .shapes import EMPTY, at, quads

NEUTRAL = ((148, 151, 156), (112, 115, 120))   # body and accent of a garage that nobody uses
SIGN_M = (4.0, 1.6)      # in the shape of its cell on the sheet
SIGN_FOOT_M, SIGN_AHEAD_M = 4.26, 0.30   # its lower edge above the ground; from the garage's front towards the lane


def box_teams(n_cars: int, boxes: int) -> tuple[Livery | None, ...]:
    """The team of every box as race/pitstops.py sends the cars there, None where nobody stops."""
    teams = badges(n_cars)
    return tuple(teams[k] if k < len(teams) else None for k in range(boxes))


def team_colours(teams: Sequence[Livery | None] | None, boxes: int) -> tuple[np.ndarray, np.ndarray]:
    """(body, accent) of every box, 0..1. Without a field the invented teams stand there."""
    teams = [LIVERIES[k % len(LIVERIES)] for k in range(boxes)] if teams is None else teams
    pairs = np.array([(team.body, team.accent) if team else NEUTRAL for team in teams]) / 255
    return pairs[:, 0], pairs[:, 1]


def garage_signs(area, teams: Sequence[Livery | None]) -> tuple[MeshData, np.ndarray, np.ndarray]:
    """(mesh on flat ground, uvs, foot of every vertex) of the boards over the doors that are used."""
    used = np.flatnonzero([team is not None for team in teams])
    if not len(used):
        return EMPTY, np.zeros((0, 2)), np.zeros((0, 2))
    wide, high = SIGN_M
    out = area.box_out[used]
    front = area.garage[used] - out * SIGN_AHEAD_M
    right = np.column_stack([out[:, 1], -out[:, 0]]) * wide / 2   # for somebody in the lane who looks at the garages
    corners = np.stack([at(front + way * right, SIGN_FOOT_M + up) for way, up in ((-1, 0), (1, 0), (1, high), (-1, high))], axis=1)
    cells = [decal_sheet.place("sign", row, len(used)) for row in range(len(used))]
    uvs = np.array([[(u0, v0), (u1, v0), (u1, v1), (u0, v1)] for u0, v0, u1, v1 in cells])
    return quads(corners, (1.0, 1.0, 1.0)), uvs.reshape(-1, 2), np.repeat(area.garage[used], 4, axis=0)
