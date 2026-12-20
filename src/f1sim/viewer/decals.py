"""Emblems, numbers and names on a car: a few textured rectangles that lie on the panels of car_mesh.py."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, NodePath, SamplerState,
                          TransparencyAttrib)
from ursina import Texture

from f1sim.track.mesh import MeshData

from . import decal_sheet
from .car_mesh import brightness, panel
from .liveries import badges

LIFT_M = 0.006           # off the panel, so that the two do not flicker
_VERTEX = np.dtype([("at", "<f4", 3), ("colour", "u1", 4), ("uv", "<f4", 2)])
# On the sides: (decal, panel, from and to along it, from and to up it); -1 is its rear and lower edge, 1 the front and upper
SIDES = (("emblem", "sidepod", (0.00, 0.34), (-0.80, 0.80)),
         ("emblem", "cover", (0.36, 0.63), (0.02, 0.90)),
         ("fin number", "fin", (-0.92, -0.12), (-0.26, 0.90)))
# On top: (decal, panel, from and to along it, share of its width, reads from the front)
TOPS = (("number", "nose", (0.38, 0.92), 0.86, True), ("name", "wing", (-0.95, 0.95), 0.98, False))


def car_decals(row: int, teams: int, second: bool, length: float, width: float) -> tuple[MeshData, np.ndarray]:
    """(mesh, uvs), four corners for each decal: lower left, lower right, upper right, upper left as it is read."""
    corners, uvs = [], []
    for name, on, along, up in SIDES:
        for side in (-1, 1):
            corners.append(_on_side(panel(on, length, width), side, along, up))
            uvs.append(_uv(name, row, teams, second))
    for name, on, along, share, to_front in TOPS:
        corners.append(_on_top(panel(on, length, width), along, share, to_front))
        uvs.append(_uv(name, row, teams, second))
    light = np.repeat([min(1.0, brightness(_outwards(quad))) for quad in corners], 4)
    base = np.arange(len(corners))[:, None] * 4
    mesh = MeshData(np.vstack(corners), np.vstack([base + [0, 1, 2], base + [0, 2, 3]]),
                    np.column_stack([light, light, light, np.ones_like(light)]))
    return mesh, np.vstack(uvs)


def _outwards(quad: np.ndarray) -> np.ndarray:
    """Unit vector away from the car. The corners run anticlockwise as they are read, in a left-handed world."""
    normal = np.cross(quad[3] - quad[0], quad[1] - quad[0])
    return normal / np.linalg.norm(normal)


def _uv(name: str, row: int, teams: int, second: bool) -> np.ndarray:
    if "number" in name:
        name = f"{name} {1 + second}"
    u0, v0, u1, v1 = decal_sheet.place(name, row, teams)
    return np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])


def _size_at(block, along: float) -> tuple[float, float, float]:
    """(half width, half height, z) of a panel at -1 (rear) to 1 (front)."""
    centre, rear, front, depth = block
    half = [(r + (f - r) * (along + 1) / 2) / 2 for r, f in zip(rear, front)]
    return half[0], half[1], centre[2] + along * depth / 2


def _on_side(block, side: int, along, up) -> np.ndarray:
    """Seen from the right the nose points to the right, from the left to the left."""
    x, y, _ = block[0]

    def point(a, b):
        wide, high, z = _size_at(block, a)
        return side * (x + wide + LIFT_M), y + b * high, z
    left, right = along[::side]
    return np.array([point(left, up[0]), point(right, up[0]), point(right, up[1]), point(left, up[1])])


def _on_top(block, along, share: float, to_front: bool) -> np.ndarray:
    x, y, _ = block[0]
    narrow = share * min(_size_at(block, a)[0] for a in along)  # a rectangle, also on a panel that tapers

    def point(a, across):
        _, high, z = _size_at(block, a)
        return x + across * narrow, y + high + LIFT_M, z
    way = -1 if to_front else 1
    near, far = along[::way]
    return np.array([point(near, -way), point(near, way), point(far, way), point(far, -way)])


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


def attach_decals(car: NodePath, c: int, n_cars: int, length: float, width: float) -> NodePath:
    """The decals of car `c` in a field of teams, as one more thing to draw."""
    teams = len(badges(n_cars))
    node = GeomNode("decals")
    node.addGeom(_geom(*car_decals(c % teams, teams, c >= teams, length, width)))
    path = car.attachNewNode(node)
    path.setTexture(sheet_texture(n_cars)._texture)
    path.setTransparency(TransparencyAttrib.MAlpha)
    path.setDepthWrite(False)
    path.setDepthOffset(1)
    return path


def _geom(mesh: MeshData, uvs: np.ndarray) -> Geom:
    rows = np.zeros(len(mesh.vertices), dtype=_VERTEX)
    rows["at"], rows["uv"] = mesh.vertices, uvs
    rows["colour"] = np.clip(mesh.colors * 255 + 0.5, 0, 255)
    data = GeomVertexData("decals", GeomVertexFormat.getV3c4t2(), Geom.UHStatic)
    data.uncleanSetNumRows(len(rows))
    memoryview(data.modifyArray(0)).cast("B")[:] = rows.tobytes()
    triangles = GeomTriangles(Geom.UHStatic)
    for corners in mesh.triangles.tolist():
        triangles.addVertices(*corners)
    geom = Geom(data)
    geom.addPrimitive(triangles)
    return geom
