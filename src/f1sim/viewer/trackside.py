"""Barriers where data/runoff puts them, catch fences behind them and advertising boards on them. Pure numpy and PIL.

On a layout without data/runoff (the older circuits) the barrier stands at a fixed distance, as it always did. The boards
are generic: invented words and plain shapes, no real brand. How much of the barrier data is mapped: data/runoff/SOURCE.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from f1sim.track.mesh import MeshData
from f1sim.track.runoff import LEFT, RIGHT, load_runoff

from .emblems import lettering
from .shapes import EMPTY, at, merge, quads

ARMCO = ((0.0, 0.35, 0.42), (0.35, 0.72, 0.74), (0.72, 1.1, 0.60))  # (low, high, grey) of the rail's tiers [E]
WALL_HIGH_M, WALL_RGB = 1.0, (0.80, 0.80, 0.78)   # concrete blocks of a street circuit [E]
FENCE_BACK_M = 0.35        # from the barrier's face to the catch fence [E]
WALL_DEEP_M = FENCE_BACK_M + 0.15   # the back of a concrete wall, which carries the fence
FENCE_TOP_M = 4.0          # debris fences stand about 3 to 4.5 m high [E]
FENCE_TILE_M = 1.0         # the fence texture repeats this often
POST_EVERY = 2             # stations from one fence post to the next (4 m)
POST_WIDE_M, POST_RGB = 0.14, (0.30, 0.31, 0.33)   # [E]
TYRES_FROM_M = 20.0        # a barrier this far off stands at the end of a run-off zone, behind a tyre wall [E]
TYRE_DEEP_M, TYRE_HIGH_M = 0.7, 1.0   # a few rows of tyres, bolted and belted [E]
TYRE_RGB, BELT_RGB = (0.09, 0.09, 0.10), ((0.80, 0.12, 0.10), (0.92, 0.92, 0.92))
BOARD_STATIONS = 4         # one board covers this many stations (8 m)
BOARD_SLOTS = (5, 3)       # of every 5 places for a board, the first 3 have one
BOARD_LOW_M, BOARD_HIGH_M = 1.15, 2.05   # above the rail [E]
BOARD_FROM_FACE_M = 0.15   # between the barrier's face and the fence
BOARDS_WITHIN_M = 30.0     # further off nobody would read them
BOARD_BENT_M = 1.0         # a board is left out where the barrier moves more than this along it
BACK_M, BACK_RGB = 0.08, (0.35, 0.36, 0.38)
CLEAR_M = 1.2              # least room between anything of the barrier and another piece of road
LEAP_M = 4.0               # a larger step between two stations is drawn as a gap, not as a wall across the run-off
SMOOTH_STATIONS = 9        # the data's steps of 5 m and its noise are averaged over this many stations (18 m)

BOARD_PX = (1024, 128)
BOARDS = (  # (words, ground, letters, stripe): invented, so that this copy shows no real brand
    ("GRAND PRIX", (200, 30, 35), (255, 255, 255), (255, 210, 0)),
    ("FULL THROTTLE", (20, 20, 24), (255, 200, 0), (220, 30, 35)),
    ("APEX", (0, 110, 190), (255, 255, 255), (255, 255, 255)),
    ("RACE DAY", (245, 245, 245), (20, 20, 24), (220, 30, 35)),
    ("SLIPSTREAM", (0, 140, 95), (255, 255, 255), (20, 20, 24)),
    ("POLE POSITION", (250, 160, 0), (20, 20, 24), (20, 20, 24)),
    ("CHEQUERED FLAG", (35, 35, 120), (255, 255, 255), (255, 255, 255)),
    ("PIT LANE", (130, 20, 120), (255, 255, 255), (255, 200, 0)),
)


@dataclass(frozen=True, eq=False)
class Side:
    """Per station of one side: the road's edge, the way out, the barrier's distance beyond the edge, and whether it stands."""
    edge: np.ndarray
    out: np.ndarray
    away: np.ndarray
    keep: np.ndarray
    s: np.ndarray
    length: float

    def __post_init__(self):
        if not len(self.edge) == len(self.out) == len(self.away) == len(self.keep) == len(self.s):
            raise ValueError("a side needs one value of each per station")

    def line(self, extra: float = 0.0) -> np.ndarray:
        return self.edge + self.out * (self.away + extra)[:, None]

    @property
    def joined(self) -> np.ndarray:
        """Whether a piece is drawn from each station to the next."""
        after = np.roll(self.keep, -1)
        return self.keep & after & (np.abs(np.roll(self.away, -1) - self.away) <= LEAP_M)


def barrier_distances(track, setback: float) -> np.ndarray:
    """(n, 2) metres beyond the edge, LEFT and RIGHT: data/runoff where it knows this road, else `setback`."""
    beside = load_runoff(track)
    if beside is None:
        return np.full((len(track.s), 2), float(setback))
    half = SMOOTH_STATIONS // 2
    padded = np.concatenate([beside.barrier[-half:], beside.barrier, beside.barrier[:half]]).astype(float)
    kernel = np.ones(SMOOTH_STATIONS) / SMOOTH_STATIONS
    return np.column_stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(2)])


def sides(track, gap, setback: float, area) -> tuple[Side, Side]:
    """Left then right. `gap`: metres from points to the nearest edge of any road. It goes round the pits."""
    distances, made = barrier_distances(track, setback), []
    for column, side, edge, out in ((LEFT, 1, track.left, track.normal), (RIGHT, -1, track.right, -track.normal)):
        away, wanted = distances[:, column], np.ones(len(edge), dtype=bool)
        if area:
            away, wanted = area.rail(away, side)
        face, back = edge + out * away[:, None], edge + out * (away + WALL_DEEP_M)[:, None]
        clear = wanted & (gap(face) > np.maximum(away - 1.5, CLEAR_M)) & (gap(back) > CLEAR_M)  # not on another piece of road
        made.append(Side(edge, out, away, clear, track.s, track.length))
    return made[0], made[1]


def barriers(sides_: tuple[Side, Side], street: bool) -> MeshData:
    """Steel rail, or concrete on a street circuit; tyre walls in front of it at the end of a run-off; fence posts and the
    fence's top rail; the backs of the boards."""
    parts = []
    for side in sides_:
        joined = side.joined
        a, b = side.line(), np.roll(side.line(), -1, axis=0)
        tiers = ((0.0, WALL_HIGH_M, np.array(WALL_RGB)),) if street else [(lo, hi, np.array((g, g, g * 1.03))) for lo, hi, g in ARMCO]
        for low, high, rgb in tiers:
            parts.append(quads(_ring(a, b, low, high)[joined], rgb))
        if street:
            back = side.line(WALL_DEEP_M)
            parts.append(quads(_flat(a, b, back, np.roll(back, -1, axis=0), WALL_HIGH_M)[joined], np.array(WALL_RGB) * 1.08))
        parts += [_tyres(side, joined), _posts(side), _top_rail(side, joined), _board_backs(side)]
    return merge(parts)


def fences(sides_: tuple[Side, Side]) -> tuple[MeshData, np.ndarray]:
    """The wire mesh of the catch fences, to be drawn with fence_texture(); its uvs."""
    meshes, uvs = [], []
    for side in sides_:
        joined = side.joined
        a = side.line(FENCE_BACK_M)
        b = np.roll(a, -1, axis=0)
        meshes.append(quads(_ring(a, b, 0.0, FENCE_TOP_M)[joined], (1.0, 1.0, 1.0)))
        u0 = side.s / FENCE_TILE_M
        u1 = u0 + _step(side) / FENCE_TILE_M
        top = FENCE_TOP_M / FENCE_TILE_M
        corners = np.stack([np.column_stack([u0, 0 * u0]), np.column_stack([u1, 0 * u0]),
                            np.column_stack([u1, 0 * u0 + top]), np.column_stack([u0, 0 * u0 + top])], axis=1)
        uvs.append(corners[joined].reshape(-1, 2))
    return merge(meshes), np.vstack(uvs)


def boards(sides_: tuple[Side, Side]) -> tuple[MeshData, np.ndarray]:
    """Advertising boards along the barrier, to be drawn with board_texture(); their uvs."""
    meshes, uvs = [], []
    for number, side in enumerate(sides_):
        first, design = _board_slots(side, number)
        if not len(first):
            continue
        k = first[:, None] + np.arange(BOARD_STATIONS)[None]            # (boards, pieces)
        n = len(side.s)
        a, b = side.line(BOARD_FROM_FACE_M)[k % n], side.line(BOARD_FROM_FACE_M)[(k + 1) % n]
        meshes.append(quads(_ring(a.reshape(-1, 2), b.reshape(-1, 2), BOARD_LOW_M, BOARD_HIGH_M), (1.0, 1.0, 1.0)))
        piece = np.arange(BOARD_STATIONS)[None].repeat(len(first), axis=0).ravel()
        if number == RIGHT:  # seen from the road, the right-hand barrier runs from right to left
            piece = BOARD_STATIONS - 1 - piece
        row = np.repeat(design, BOARD_STATIONS)
        u0, u1 = piece / BOARD_STATIONS, (piece + 1) / BOARD_STATIONS
        if number == RIGHT:
            u0, u1 = u1, u0
        v0, v1 = 1 - (row + 1) / len(BOARDS), 1 - row / len(BOARDS)
        uvs.append(np.stack([np.column_stack([u0, v0]), np.column_stack([u1, v0]), np.column_stack([u1, v1]),
                             np.column_stack([u0, v1])], axis=1).reshape(-1, 2))
    return merge(meshes), (np.vstack(uvs) if uvs else np.zeros((0, 2)))


def fence_texture() -> Image.Image:
    """A diamond wire mesh on a clear ground; mipmaps fade it into a light haze far away."""
    size, cells = 128, 4
    y, x = np.mgrid[0:size, 0:size] / size * cells
    wire = np.minimum(np.abs((x + y) % 1 - 0.5), np.abs((x - y) % 1 - 0.5))
    alpha = np.clip(1.0 - wire / 0.06, 0, 1)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = (118, 122, 126)
    rgba[..., 3] = (alpha * 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def board_texture() -> Image.Image:
    """One row for each design of BOARDS, top to bottom."""
    wide, high = BOARD_PX
    sheet = Image.new("RGB", (wide, high * len(BOARDS)))
    for row, (words, ground, ink, stripe) in enumerate(BOARDS):
        board = Image.new("RGB", (wide, high), ground)
        draw = ImageDraw.Draw(board)
        draw.rectangle((0, high - 14, wide, high), fill=stripe)
        draw.polygon([(wide - 150, 0), (wide - 90, 0), (wide - 150, high - 14), (wide - 210, high - 14)], fill=stripe)
        draw.polygon([(150, 0), (210, 0), (150, high - 14), (90, high - 14)], fill=stripe)
        text = lettering(words, (wide - 460, high - 34), ink)
        board.paste(text, ((wide - text.width) // 2, (high - 14 - text.height) // 2), text)
        sheet.paste(board, (0, row * high))
    return sheet


def _ring(a, b, low: float, high: float) -> np.ndarray:
    """(N, 4, 3) upright quads from points a to points b."""
    return np.stack([at(a, low), at(b, low), at(b, high), at(a, high)], axis=1)


def _flat(a, b, c, d, height: float) -> np.ndarray:
    """(N, 4, 3) level quads a, b, d, c at `height`: a and b in front, c and d behind."""
    return np.stack([at(a, height), at(b, height), at(d, height), at(c, height)], axis=1)


def _step(side: Side) -> np.ndarray:
    return (np.roll(side.s, -1) - side.s) % side.length


def _tyres(side: Side, joined) -> MeshData:
    """A tyre wall with a belt of alternate colours, in front of a barrier at the end of a run-off."""
    here = joined & (side.away >= TYRES_FROM_M) & (np.roll(side.away, -1) >= TYRES_FROM_M)
    if not here.any():
        return EMPTY
    a = side.line(-TYRE_DEEP_M)
    b = np.roll(a, -1, axis=0)
    face, rear = side.line(), np.roll(side.line(), -1, axis=0)
    belt = np.array(BELT_RGB)[(np.arange(len(a)) // 2) % 2]
    return merge([quads(_ring(a, b, 0.0, 0.25)[here], TYRE_RGB), quads(_ring(a, b, 0.25, TYRE_HIGH_M)[here], belt[here]),
                  quads(_flat(a, b, face, rear, TYRE_HIGH_M)[here], np.array(TYRE_RGB) * 1.6)])


def _posts(side: Side) -> MeshData:
    """Thin uprights of the catch fence, facing the road."""
    k = np.flatnonzero(side.keep & (np.arange(len(side.s)) % POST_EVERY == 0))
    if not len(k):
        return EMPTY
    middle, along = side.line(FENCE_BACK_M)[k], np.column_stack([-side.out[k, 1], side.out[k, 0]])
    a, b = middle - along * POST_WIDE_M / 2, middle + along * POST_WIDE_M / 2
    return quads(_ring(a, b, 0.0, FENCE_TOP_M + 0.1), POST_RGB)


def _top_rail(side: Side, joined) -> MeshData:
    a = side.line(FENCE_BACK_M)
    return quads(_ring(a, np.roll(a, -1, axis=0), FENCE_TOP_M - 0.06, FENCE_TOP_M + 0.02)[joined], POST_RGB)


def _board_backs(side: Side) -> MeshData:
    """Plain backs, so that from behind nobody reads the words mirrored."""
    first, _ = _board_slots(side, 0)
    if not len(first):
        return EMPTY
    k = (first[:, None] + np.arange(BOARD_STATIONS)[None]).ravel()
    n = len(side.s)
    line = side.line(BOARD_FROM_FACE_M + BACK_M)
    return quads(_ring(line[k % n], line[(k + 1) % n], BOARD_LOW_M, BOARD_HIGH_M), BACK_RGB)


def _board_slots(side: Side, number: int) -> tuple[np.ndarray, np.ndarray]:
    """First station of each board, and which design it shows."""
    n = len(side.s) // BOARD_STATIONS * BOARD_STATIONS
    slot = np.arange(n // BOARD_STATIONS)
    k = slot[:, None] * BOARD_STATIONS + np.arange(BOARD_STATIONS + 1)[None]
    k %= len(side.s)
    away = side.away[k]
    whole = side.keep[k].all(axis=1) & side.joined[k[:, :-1]].all(axis=1)
    near = (away.max(axis=1) < BOARDS_WITHIN_M) & (np.ptp(away, axis=1) <= BOARD_BENT_M)
    every, have = BOARD_SLOTS
    wanted = slot % every < have
    chosen = slot[whole & near & wanted]
    return chosen * BOARD_STATIONS, (chosen * 3 + number) % len(BOARDS)
