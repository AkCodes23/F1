"""Trees and crowds as cards with a picture on them: far fewer triangles than solids, and rounder. Pure numpy and PIL.

The pictures are drawn here in code, so the project ships no image files. How they look is [E], by eye.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from f1sim.track.mesh import MeshData

VARIANTS, CARD_PX = 4, (256, 256)          # pictures side by side, and the size of one
CARD_WIDE = {"conifer": 0.62, "broadleaf": 1.02, "palm": 0.86}   # width of a card as a share of the tree's height
CARDS = 3                                   # upright cards through each trunk
CROWD_ROWS, CROWD_PX, CROWD_TILE_M = 8, (1024, 64), 32.0
CROWD_HIGH_M = 1.15
SHIRTS = np.array([(214, 38, 36), (238, 238, 236), (34, 64, 150), (246, 140, 30), (28, 28, 34), (238, 208, 60), (30, 130, 110),
                   (120, 124, 130), (238, 238, 236), (180, 36, 40), (64, 92, 140), (92, 66, 52)])
SKIN = np.array([(222, 180, 150), (198, 150, 118), (150, 104, 76), (96, 66, 50), (232, 194, 168)])


def cards(kind: str, spots: np.ndarray, height: np.ndarray, turn: np.ndarray, tint: np.ndarray) -> tuple[MeshData, np.ndarray]:
    """One tree at each ground position, with its uvs on tree_picture(kind). `tint` (N, 3) multiplies its colours."""
    n = len(spots)
    angle = turn[:, None] + np.arange(CARDS) * np.pi / CARDS
    half = (height * CARD_WIDE[kind] / 2)[:, None, None] * np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    middle = spots[:, None, :]
    left, right = middle - half, middle + half
    low, high = np.zeros((n, CARDS)), np.broadcast_to(height[:, None], (n, CARDS))
    point = lambda p, h: np.stack([p[..., 0], h, p[..., 1]], axis=-1)
    corners = np.stack([point(left, low), point(right, low), point(right, high), point(left, high)], axis=2).reshape(-1, 3)
    which = (np.arange(n)[:, None] + np.arange(CARDS)) % VARIANTS
    edge = 0.5 / CARD_PX[0]
    u0, u1 = (which + edge) / VARIANTS, (which + 1 - edge) / VARIANTS
    uvs = np.stack([np.stack([u, np.full_like(u, v)], axis=-1) for u, v in ((u0, 0.004), (u1, 0.004), (u1, 0.996), (u0, 0.996))], axis=2)
    base = np.arange(n * CARDS)[:, None] * 4
    rgba = np.ones((n * CARDS * 4, 4))
    rgba[:, :3] = np.repeat(np.clip(tint, 0, 1.4) / 1.4, CARDS * 4, axis=0)
    return MeshData(corners, np.vstack([base + [0, 1, 2], base + [0, 2, 3]]), rgba), uvs.reshape(-1, 2)


@lru_cache(maxsize=3)
def tree_picture(kind: str) -> Image.Image:
    wide, high = CARD_PX
    sheet = Image.new("RGBA", (wide * VARIANTS, high), (0, 0, 0, 0))
    draw = {"conifer": _conifer, "broadleaf": _broadleaf, "palm": _palm}[kind]
    for k in range(VARIANTS):
        sheet.paste(_bled(draw(np.random.default_rng(100 + k))), (k * wide, 0))
    return sheet


def _blank() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    picture = Image.new("RGBA", (CARD_PX[0] * 2, CARD_PX[1] * 2), (0, 0, 0, 0))   # twice as large, for smooth edges
    return picture, ImageDraw.Draw(picture)


def _bled(picture: Image.Image) -> Image.Image:
    """At its final size, with the colour of the leaves also where it is clear, so that edges get no dark rim."""
    small = picture.resize(CARD_PX, Image.LANCZOS)
    rgba = np.asarray(small).astype(float)
    solid = rgba[..., 3:] / 255
    blurred = np.asarray(small.filter(ImageFilter.GaussianBlur(9))).astype(float)
    around = blurred[..., :3]
    mean = (rgba[..., :3] * solid).sum(axis=(0, 1)) / max(solid.sum(), 1)
    known = np.clip(blurred[..., 3:] / 60, 0, 1)
    filled = rgba[..., :3] * solid + (1 - solid) * (around * known + mean * (1 - known))
    return Image.fromarray(np.dstack([filled, rgba[..., 3]]).clip(0, 255).astype(np.uint8), "RGBA")


def _dab(draw, x: float, y: float, r: float, rgb) -> None:
    draw.ellipse((x - r, y - r * 0.8, x + r, y + r * 0.8), fill=(*(int(np.clip(v, 0, 255)) for v in rgb), 255))


def _broadleaf(rng) -> Image.Image:
    picture, draw = _blank()
    w, h = picture.size
    draw.polygon([(w * 0.47, h), (w * 0.53, h), (w * 0.515, h * 0.5), (w * 0.485, h * 0.5)], fill=(74, 58, 44, 255))
    lumps = [(0.5 + rng.uniform(-0.27, 0.27), rng.uniform(0.20, 0.62), rng.uniform(0.13, 0.22)) for _ in range(11)] + [(0.5, 0.40, 0.30)]
    for x, y, _ in lumps[:6]:
        draw.line([(w * 0.5, h * 0.72), (w * x, h * (y + 0.05))], fill=(66, 52, 40, 255), width=7)
    made = []
    for x, y, r in lumps:
        for _ in range(int(2600 * r)):
            a, d = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform()) * r
            dx, dy = d * np.cos(a), d * np.sin(a) * 0.86
            light = 0.55 - 0.75 * dy / r + 0.12 * dx / r + rng.normal(0, 0.16)   # the upper side of every lump catches the sky
            made.append((light + 0.5 * (0.45 - y), x + dx, y + dy, rng.uniform(3.0, 7.0)))
    made.sort()                                                                   # deep and dark first
    for light, x, y, r in made:
        tone = 0.32 + 0.62 * np.clip(light, 0, 1.25)
        _dab(draw, w * x, h * np.clip(y, 0.02, 0.98), r, np.array([104, 140, 62]) * tone + (12 * light, 6 * light, 0))
    return picture


def _conifer(rng) -> Image.Image:
    picture, draw = _blank()
    w, h = picture.size
    draw.polygon([(w * 0.48, h), (w * 0.52, h), (w * 0.503, h * 0.1), (w * 0.497, h * 0.1)], fill=(64, 50, 40, 255))
    for level in np.linspace(0.90, 0.015, 46):                                    # from the ground up: higher ones hang over lower ones
        reach = 0.46 * (level ** 0.92) * rng.uniform(0.80, 1.06)
        for side in (-1, 1):
            for _ in range(int(8 + 12 * level)):
                out = reach * rng.uniform(0.03, 1.0)
                x, y = 0.5 + side * out, level + 0.05 + 0.13 * out + rng.uniform(-0.016, 0.016)
                tone = 0.50 + 0.55 * rng.uniform() * (0.4 + out / reach * 0.6) - 0.12 * (out / reach < 0.4)
                rgb = tuple(int(v * tone) for v in (92, 124, 78))
                draw.line([(w * (0.5 + side * out * 0.35), h * (y - 0.045)), (w * x, h * y)], fill=(*rgb, 255), width=int(rng.uniform(4, 8)))
                draw.line([(w * x, h * y), (w * (x + side * 0.012), h * (y + 0.022))], fill=(*rgb, 255), width=5)
    return picture


def _palm(rng) -> Image.Image:
    picture, draw = _blank()
    w, h = picture.size
    lean = rng.uniform(-0.05, 0.05)
    t = np.linspace(0, 1, 26)
    trunk = np.column_stack([0.5 + lean * (t - 1) ** 2, 0.99 - 0.70 * t])
    for k, (a, b) in enumerate(zip(trunk, trunk[1:])):
        tone = 1.0 if k % 2 else 0.82
        draw.line([tuple(a * (w, h)), tuple(b * (w, h))], fill=(int(134 * tone), int(108 * tone), int(80 * tone), 255), width=int(15 - 6 * t[k]))
    top = trunk[-1]
    fronds = sorted(rng.permutation(np.linspace(-0.25 * np.pi, 1.25 * np.pi, 21)), key=lambda a: -abs(np.sin(a)))[::-1]
    for a in fronds:
        reach, drop = rng.uniform(0.33, 0.44), rng.uniform(0.18, 0.34)
        s = np.linspace(0, 1, 34)
        path = np.column_stack([top[0] + reach * np.cos(a) * s, top[1] - reach * 0.75 * np.sin(a) * s + drop * s**2])
        tone = 0.62 + 0.45 * max(np.sin(a), 0) + rng.uniform(-0.08, 0.08)
        rgb = tuple(int(v * tone) for v in (104, 138, 66))
        draw.line([tuple(p * (w, h)) for p in path], fill=(*rgb, 255), width=4)
        for k in range(3, 34):
            long = 0.085 * np.sin(np.pi * min(s[k] * 0.85 + 0.12, 1)) + 0.012
            for side in (-1, 1):
                tip = path[k] + (0.45 * long * np.cos(a) + side * 0.3 * long * np.sin(a), long * 0.85)
                draw.line([tuple(path[k] * (w, h)), tuple(tip * (w, h))], fill=(*rgb, 255), width=4)
    return picture


@lru_cache(maxsize=1)
def crowd_picture() -> Image.Image:
    """Rows of people on their seats, clear above them. Each row of the picture is another row of people."""
    rng = np.random.default_rng(12)
    wide, high = CROWD_PX
    sheet = Image.new("RGBA", (wide * 2, high * 2 * CROWD_ROWS), (90, 92, 98, 0))
    draw = ImageDraw.Draw(sheet)
    seat = 2 * wide * 0.55 / CROWD_TILE_M
    for row in range(CROWD_ROWS):
        floor = (row + 1) * 2 * high
        for k in range(int(2 * wide / seat)):
            x = (k + 0.5) * seat
            draw.rectangle((x - seat * 0.42, floor - 46, x + seat * 0.42, floor), fill=(58, 70, 96, 255))         # the seat
            if rng.random() > 0.86:
                continue
            x, up = x + rng.normal(0, 1.8), floor - 64 - rng.uniform(0, 26)
            shirt, skin = SHIRTS[rng.integers(len(SHIRTS))], SKIN[rng.integers(len(SKIN))]
            shade = rng.uniform(0.75, 1.05)
            colour = lambda rgb, s=1.0: (*(int(v * shade * s) for v in rgb), 255)
            draw.rounded_rectangle((x - 12, up, x + 12, floor), 8, fill=colour(shirt))
            draw.rectangle((x - 12, up + 26, x + 12, floor), fill=colour(shirt, 0.62))                            # arms and lap in shade
            if rng.random() < 0.18:                                                                              # arms up
                draw.line([(x - 10, up + 6), (x - 15, up - 24)], fill=colour(skin), width=6)
                draw.line([(x + 10, up + 6), (x + 15, up - 24)], fill=colour(skin), width=6)
            draw.ellipse((x - 7.5, up - 18, x + 7.5, up + 1), fill=colour(skin))
            hair = SHIRTS[rng.integers(len(SHIRTS))] if rng.random() < 0.55 else np.array((52, 40, 32))
            draw.pieslice((x - 8.5, up - 20, x + 8.5, up - 1), 180, 360, fill=colour(hair))
    return sheet.resize((wide, high * CROWD_ROWS), Image.LANCZOS)


def crowd(left: np.ndarray, right: np.ndarray, floor: np.ndarray, rng) -> tuple[MeshData, np.ndarray]:
    """People along rows from `left` to `right` (N, 2) that stand on `floor` metres; uvs on crowd_picture()."""
    n = len(left)
    run = np.linalg.norm(right - left, axis=1) / CROWD_TILE_M
    start, row = rng.uniform(0, 1, n), rng.integers(CROWD_ROWS, size=n)
    point = lambda p, h: np.column_stack([p[:, 0], h, p[:, 1]])
    top = floor + CROWD_HIGH_M
    corners = np.stack([point(left, floor), point(right, floor), point(right, top), point(left, top)], axis=1)
    v0, v1 = 1 - (row + 0.99) / CROWD_ROWS, 1 - (row + 0.02) / CROWD_ROWS
    uvs = np.stack([np.column_stack(c) for c in ((start, v0), (start + run, v0), (start + run, v1), (start, v1))], axis=1)
    base = np.arange(n)[:, None] * 4
    return (MeshData(corners.reshape(-1, 3), np.vstack([base + [0, 1, 2], base + [0, 2, 3]]), np.ones((4 * n, 4))), uvs.reshape(-1, 2))
