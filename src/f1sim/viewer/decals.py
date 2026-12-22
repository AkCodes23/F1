"""Emblems, numbers and names on a car. They are not stuck on: the shader of the car paints them where these zones say, so
they follow its curves, take its light, and cost nothing to draw.
"""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

from panda3d.core import SamplerState
from ursina import Texture

from . import decal_sheet
from .liveries import badges

SIDE, TOP, BACK = "side", "top", "back"      # from where a zone is looked at


class Zone(NamedTuple):
    decal: str                     # emblem, name or number
    face: str
    across: tuple[float, float]    # m on the car: z on a side, x elsewhere
    up: tuple[float, float]        # y on a side and at the back, z on top
    from_front: bool = False       # on top: whoever reads it stands in front of the car


ZONES = (Zone("name", SIDE, (-0.90, 0.02), (0.385, 0.590)), Zone("emblem", SIDE, (-1.03, -0.69), (0.500, 0.840)),
         Zone("number", SIDE, (-1.66, -1.42), (0.670, 0.830)), Zone("name", SIDE, (-2.76, -2.41), (0.640, 0.718)),
         Zone("number", TOP, (-0.115, 0.115), (2.10, 2.25), True), Zone("emblem", TOP, (-0.095, 0.095), (1.60, 1.79), True),
         Zone("name", TOP, (-0.44, 0.44), (-2.60, -2.40), True), Zone("name", BACK, (-0.36, 0.36), (0.895, 1.000)))


def cell(decal: str, second: bool, on_accent: bool) -> str:
    """The picture on the sheet for this decal on this ground."""
    if decal == "number":
        return f"{'fin number' if on_accent else 'number'} {1 + second}"
    return f"{decal}{' on body' if decal == 'name' and not on_accent else ''}"


def corners(zone: Zone, side: int = 1) -> list[tuple[float, float]]:
    """(across, up) of its lower left and upper right corner as it is read. `side`: +1 the right side of the car."""
    a, b = sorted(zone.across)
    low, high = sorted(zone.up)
    if zone.face == SIDE:                  # the nose points right when seen from the right, left from the left
        return [(a, low), (b, high)] if side > 0 else [(b, low), (a, high)]
    if zone.face == TOP and zone.from_front:   # reading it, the back of the car is up
        return [(b, high), (a, low)]
    return [(a, low), (b, high)]


def _in_row(name: str) -> tuple[float, float, float, float]:
    """(u0, down to the lower edge, u1, down to the upper edge): u of the sheet, the rest in rows."""
    left, top, wide, high = decal_sheet.CELLS[name]
    return left / decal_sheet.WIDE, (top + high) / decal_sheet.ROW, (left + wide) / decal_sheet.WIDE, top / decal_sheet.ROW


def shader_source() -> str:
    """GLSL: vec4 decal(place on the car, normal of the car, share of the accent there), linear colour and opacity."""
    lines = ["vec4 seen_at(vec4 on, vec2 share, vec2 dx, vec2 dy) {",
             "    vec2 at = mix(on.xy, on.zw, share); vec2 size = on.zw - on.xy;",
             "    vec2 flip = vec2(1.0, -1.0 / team.y);",
             "    vec4 seen = textureGrad(sheet, vec2(at.x, 1.0 - (team.x + at.y) / team.y), dx * size * flip, dy * size * flip);",
             "    return vec4(pow(seen.rgb, vec3(2.2)), seen.a);", "}",
             "vec4 decal(vec3 p, vec3 n, float second) {", "    vec3 dx = dFdx(p), dy = dFdy(p); vec2 share;",
             "    bool other = accent_rgb.w > 0.5, accent = second > 0.5; float way = n.x > 0.0 ? 1.0 : -1.0;"]
    for zone in ZONES:
        axes = {SIDE: "zy", TOP: "xz", BACK: "xy"}[zone.face]
        facing = {SIDE: "abs(n.x) > 0.35", TOP: "n.y > 0.30", BACK: "n.z < -0.25 && p.z < -2.5"}[zone.face]
        (x0, y0), (x1, y1) = corners(zone)
        size = f"vec2({x1 - x0:.4f}, {y1 - y0:.4f})"
        lines.append(f"    share = (p.{axes} - vec2({x0:.4f}, {y0:.4f})) / {size};")
        flip = "if (way < 0.0) share.x = 1.0 - share.x; " if zone.face == SIDE else ""
        turn = " * vec2(way, 1.0)" if zone.face == SIDE else ""
        chosen = _choice(zone.decal)
        lines.append(f"    if ({facing} && all(greaterThan(share, vec2(0.0))) && all(lessThan(share, vec2(1.0)))) {{ {flip}"
                     f"return seen_at({chosen}, share, dx.{axes} / {size}{turn}, dy.{axes} / {size}{turn}); }}")
    return "\n".join([*lines, "    return vec4(0.0);", "}"])


def _choice(decal: str) -> str:
    place = lambda second, on_accent: "vec4(" + ", ".join(f"{v:.6f}" for v in _in_row(cell(decal, second, on_accent))) + ")"
    return f"(accent ? (other ? {place(True, True)} : {place(False, True)}) : (other ? {place(True, False)} : {place(False, False)}))"


@lru_cache(maxsize=2)
def sheet_texture(n_cars: int) -> Texture:
    """The decals of a field of this size, for cars and garages."""
    made = Texture(decal_sheet.draw(badges(n_cars)), filtering="mipmap")
    panda = made._texture
    panda.setWrapU(SamplerState.WM_clamp)
    panda.setWrapV(SamplerState.WM_clamp)
    panda.setMinfilter(SamplerState.FT_linear_mipmap_linear)
    panda.setAnisotropicDegree(8)
    return made


def rows_in_sheet(n_cars: int) -> float:
    return decal_sheet.height(len(badges(n_cars))) / decal_sheet.ROW
