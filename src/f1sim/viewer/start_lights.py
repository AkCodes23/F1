"""The lights over the starting grid: five columns of lamps on the gantry, of which race control lights one a second.

[R] five pairs of red lights come on a second apart and go out together (race/starts.py has the times and the sources)
[E] the shape of the housing and the size of the lamps; the two upper rows are for other signals and stay dark
No graphics library here.
"""
from __future__ import annotations

import numpy as np

from f1sim.track.mesh import MeshData

from .shapes import at, boxes, faceted, merge

COLUMNS, APART_M = 5, 1.25
ROWS_M, RED_ROWS = (5.95, 6.55, 7.15, 7.75), 2      # height of each row; the lowest ones are red
LAMP_R_M, HOOD_M, SIDES = 0.24, 0.22, 20
HOUSING_M = (0.22, 2.55, 0.92)                      # deep, high and wide
GLASS_RED, GLASS_DARK, STEEL = (0.20, 0.025, 0.02), (0.045, 0.05, 0.05), (0.035, 0.037, 0.042)
LIT, LIT_CORE = (1.0, 0.03, 0.015), (1.0, 0.36, 0.26)   # at the rim, and in the middle, where the lamp is brightest
AFTER_S = 3.0                                       # how long the window still speaks of a start [E]


def lamp_panel(middle: np.ndarray, forward: np.ndarray) -> tuple[MeshData, list[MeshData]]:
    """(housings with dark glass, the lit reds of each column). `middle`: the ground below, (2,); cars come along `forward`
    and see the lamps. The first column is on their left."""
    left = np.array([-forward[1], forward[0]])
    deep, high, wide = HOUSING_M
    parts, lit = [], []
    for k in range(COLUMNS):
        spot = middle + left * (COLUMNS // 2 - k) * APART_M
        face = spot - forward * (deep / 2 + 0.01)
        parts.append(boxes(at(spot[None], ROWS_M[0] - 0.375), forward, HOUSING_M, STEEL))
        for row, up in enumerate(ROWS_M):
            parts += [_disc(face, up, left, GLASS_RED if row < RED_ROWS else GLASS_DARK), _hood(face, up, left, forward)]
        lit.append(merge([_disc(face - forward * 0.03, up, left, LIT, LIT_CORE) for up in ROWS_M[:RED_ROWS]]))
    return merge(parts), lit


def _rim(face, up: float, left, start: float = 0.0, end: float = 2 * np.pi) -> np.ndarray:
    a = np.linspace(start, end, SIDES + 1)
    flat = face + np.outer(np.cos(a) * LAMP_R_M, left)
    return np.column_stack([flat[:, 0], up + np.sin(a) * LAMP_R_M, flat[:, 1]])


def _disc(face, up: float, left, rgb, core=None) -> MeshData:
    rim = _rim(face, up, left)
    middle = np.broadcast_to([face[0], up, face[1]], (SIDES, 3))
    made = faceted(np.stack([middle, rim[:-1], rim[1:]], axis=1), np.tile(rgb, (SIDES, 1)))
    if core is not None:
        made.colors[::3, :3] = core
    return made


def _hood(face, up: float, left, forward) -> MeshData:
    """Keeps the sun off the glass: half a pipe over the lamp."""
    back = _rim(face, up, left, 0.0, np.pi)
    front = back - np.array([forward[0], 0.0, forward[1]]) * HOOD_M
    faces = np.concatenate([np.stack([back[:-1], back[1:], front[1:]], axis=1), np.stack([back[:-1], front[1:], front[:-1]], axis=1)])
    return faceted(faces, np.tile(STEEL, (len(faces), 1)))


def signal(session, followed: int) -> tuple[int, str] | None:
    """(red lights that are on, what to say below them) during a start and shortly after it, else None."""
    starts = getattr(getattr(session, "race", None), "starts", None)
    if starts is None or not starts.count:
        return None
    since = session.race.t - starts.out_at
    if starts.waiting:
        return starts.lights, ""
    if since >= AFTER_S:
        return None
    if followed == getattr(session, "player", None) or since < starts.reaction[followed]:
        return 0, "Lights out"
    return 0, f"{session.labels[followed]} reacted in {starts.reaction[followed]:.2f} s"

