"""The drawing of a car from above for the damage panel, with one colour for every part. Pillow only, no graphics library.

Drawn large and made smaller, so that edges are smooth. Every part is a little brighter in its middle, and broken parts glow.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

FINE, KEPT = 4, 2            # pixels per dp while drawing, and in the finished picture
SIZE = 1.13                  # dp on screen for each unit of the outlines below
LENGTH = 208.0               # of the car, in those units
BODY, BODY_DARK, GLASS, EDGE = (72, 78, 94), (46, 51, 63), (14, 17, 24), (255, 255, 255)
PARTS = ("wing_left", "wing_right", "floor", "engine", "gearbox", "brakes", *(f"{kind}_{corner}" for kind in ("arm", "tyre") for corner in ("fl", "fr", "rl", "rr")))
AXLES = {"f": 45.0, "r": 167.0}
TYRES = {"f": (45.0, 19.0, 38.0), "r": (43.0, 23.0, 41.0)}     # inner edge, width, height


def tyre_at(corner: str) -> tuple[float, float]:
    """The middle of a tyre in dp from the middle of the picture, down and to the right."""
    inner, wide, _ = TYRES[corner[0]]
    return (inner + wide / 2) * SIZE * (-1 if corner[1] == "l" else 1), (AXLES[corner[0]] - LENGTH / 2) * SIZE


def rounded(points, times: int = 3) -> np.ndarray:
    """An outline with its corners cut off again and again (Chaikin), which makes curves of them."""
    points = np.asarray(points, dtype=float)
    for _ in range(times):
        after = np.roll(points, -1, axis=0)
        points = np.stack([0.75 * points + 0.25 * after, 0.25 * points + 0.75 * after], axis=1).reshape(-1, 2)
    return points


def _box(x, y, w, h, soft: float = 2.0):
    """A box with small round corners."""
    a, s = np.radians([180, 225, 270]), min(soft, w / 2, h / 2)
    corner = lambda cx, cy, turn: [(cx + s * np.cos(t + turn), cy + s * np.sin(t + turn)) for t in a]
    q = np.pi / 2
    return np.array(corner(x + s, y + s, 0) + corner(x + w - s, y + s, q) + corner(x + w - s, y + h - s, 2 * q) + corner(x + s, y + h - s, 3 * q))


def _shapes():
    """(part or colour, outline, how bright, how round) from the lowest to the highest."""
    both = lambda points: [np.asarray(points, dtype=float) * (side, 1) for side in (-1, 1)]
    out = []
    for name, y in AXLES.items():                                   # wishbones, track rod
        for side, points in zip("lr", (-1, 1)):
            for inner, outer, thick in (((4, -9), (47, -3), 2.6), ((4, 13), (47, 3), 2.6), ((4, 2), (47, 0), 1.8)):
                (x1, y1), (x2, y2) = inner, outer
                out.append((f"arm_{name}{side}", np.array([(x1, y + y1 - thick / 2), (x2, y + y2 - thick / 2), (x2, y + y2 + thick / 2), (x1, y + y1 + thick / 2)]) * (points, 1), 1.0))
    out.append(("floor", rounded([(-15, 80), (15, 80), (37, 92), (43, 104), (43, 144), (30, 160), (24, 178), (-24, 178), (-30, 160), (-43, 144), (-43, 104), (-37, 92)], 2), 0.62))
    for pod in both([(11, 90), (30, 92), (38, 102), (38, 122), (29, 146), (15, 168), (8, 170), (8, 110)]):
        out.append(("floor", rounded(pod), 1.0))
    for inlet in both([(15, 91.5), (29, 93.5), (32, 97), (15, 96)]):
        out.append((GLASS, inlet, 1.0))
    for k, (y, sweep) in enumerate(((1, 7), (7, 6), (12.5, 5))):      # the elements of the front wing
        for name, side in (("wing_left", -1), ("wing_right", 1)):
            out.append((name, np.array([(3, y), (18, y - 0.5), (34, y + sweep * 0.45), (48, y + sweep), (48, y + sweep + 3.6), (34, y + sweep * 0.45 + 4.6), (18, y + 4.4), (3, y + 4.6)]) * (side, 1), 1.0 - 0.1 * k))
    for name, side in (("wing_left", -1), ("wing_right", 1)):
        out.append((name, _box(47.5 if side > 0 else -50.5, 5, 3, 19, 1.2), 1.15))
    out.append((BODY, rounded([(-3, 1), (3, 1), (6, 22), (9, 48), (13.5, 76), (15, 100), (12, 122), (-12, 122), (-15, 100), (-13.5, 76), (-9, 48), (-6, 22)], 2), 1.0))
    out.append((GLASS, rounded([(-7, 74), (7, 74), (9, 84), (8, 99), (-8, 99), (-9, 84)]), 1.0))
    out.append((BODY_DARK, rounded([(-4.6, 86), (4.6, 86), (4.6, 96), (-4.6, 96)]), 2.1))                                                   # helmet
    out += [(BODY_DARK, _box(-1.2, 69, 2.4, 14, 1), 1.5)]
    out.append(("engine", rounded([(-8, 101), (8, 101), (11, 112), (8, 146), (-8, 146), (-11, 112)], 2), 1.0))
    out.append(("gearbox", rounded([(-6.5, 149), (6.5, 149), (5, 187), (-5, 187)], 2), 1.0))
    out += [("floor", _box(-37, 190, 74, 6.4, 1.5), 1.0), ("floor", _box(-37, 198, 74, 5.2, 1.5), 0.82)]
    out += [("floor", _box(x, 187.5, 2.8, 18, 1.2), 1.15) for x in (-39.5, 36.7)]
    for name, (inner, wide, high) in TYRES.items():
        for corner, x in ((f"{name}l", -inner - wide), (f"{name}r", inner)):
            y = AXLES[name] - high / 2
            out.append((f"tyre_{corner}", _box(x, y, wide, high, 5), 0.92))
            out += [(None, _box(x + wide * share - 0.5, y + 3, 1.0, high - 6, 0.5), 1.0) for share in (0.27, 0.5, 0.73)]
            side = -1 if corner[1] == "l" else 1
            out.append(("brakes", _box(side * (inner - 3) - 1.6, AXLES[name] - 6.5, 3.2, 13, 1.4), 1.25))
    return out


def car_picture(lights: dict, size: tuple[float, float], whole: tuple) -> Image.Image:
    """The car in the middle of a picture of `size` dp. `lights`: colour of every one of PARTS, 0..1; `whole`: that of a sound part, which does not glow."""
    wide, high = round(size[0] * FINE), round(size[1] * FINE)
    car, glow = Image.new("RGBA", (wide, high)), Image.new("RGBA", (wide, high))
    for kind, outline, bright in _shapes():
        at = (np.asarray(outline) - (0, LENGTH / 2)) * SIZE * FINE + (wide / 2, high / 2)
        x0, y0 = np.floor(at.min(axis=0)).astype(int) - 2
        x1, y1 = np.ceil(at.max(axis=0)).astype(int) + 3
        mask = Image.new("L", (x1 - x0, y1 - y0))
        corners = [tuple(point) for point in at - (x0, y0)]
        ImageDraw.Draw(mask).polygon(corners, fill=255)
        if kind is None:              # a groove
            car.paste(Image.new("RGBA", mask.size, (0, 0, 0, 255)), (x0, y0), mask.point(lambda v: v * 0.28))
            continue
        tint = np.array(lights[kind][:3]) * 255 if isinstance(kind, str) else np.array(kind, dtype=float)
        middle = np.asarray(mask.filter(ImageFilter.GaussianBlur(3.2 * FINE)), dtype=float) / 255
        shade = bright * (0.70 + 0.42 * middle)
        rim = np.asarray(ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(3))), dtype=float)[..., None] / 255
        colour = np.clip(tint * shade[..., None], 0, 255) * (1 - 0.22 * rim) + 255 * 0.22 * rim
        car.paste(Image.fromarray(colour.astype(np.uint8)), (x0, y0), mask)
        if isinstance(kind, str) and tuple(lights[kind]) != tuple(whole):
            glow.paste(tuple(int(v) for v in tint) + (255,), (x0, y0), mask)
    small = (round(size[0] * KEPT), round(size[1] * KEPT))
    glow = glow.resize((small[0] // 2, small[1] // 2), Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(5)).resize(small, Image.Resampling.BILINEAR)
    glow.putalpha(glow.getchannel("A").point(lambda v: v * 0.55))
    return Image.alpha_composite(glow, car.resize(small, Image.Resampling.LANCZOS))
