"""The cars in the picture: one shared shape, painted for its team by the shader, with wheels that steer and turn, a flap that
opens, brakes that glow, a nose that can be lost and a light for the rain.
"""
from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from panda3d.core import (CullFaceAttrib, Geom, GeomNode, GeomTriangles, GeomVertexArrayFormat, GeomVertexData, GeomVertexFormat, InternalName, LODNode, LVecBase4f,
                          NodePath, OmniBoundingVolume, PTA_LVecBase4f)
from ursina import Entity

from . import quality, style
from .cameras import car_rotation
from .car_mesh import FAR, MIDDLE, NEAR, car_solids, made_of, stretch_of
from .car_paint import car_shader
from .decals import rows_in_sheet, sheet_texture
from .liveries import PATTERNS, badges
from .look import linear
from .pages import COMPOUND_NAMES

# For sessions that are not races, whose cars are not in teams
COLOURS = [(0.85, 0.10, 0.10), (0.95, 0.55, 0.05), (0.95, 0.85, 0.15), (0.10, 0.65, 0.35),
           (0.10, 0.45, 0.90), (0.60, 0.25, 0.80), (0.95, 0.50, 0.70), (0.90, 0.92, 0.95)]
NO_ACCENT = (0.07, 0.07, 0.08)
HELMETS = [(0.95, 0.85, 0.10), (0.95, 0.95, 0.95), (0.10, 0.60, 0.95), (0.95, 0.35, 0.05), (0.60, 0.95, 0.15), (0.95, 0.10, 0.45), (0.06, 0.06, 0.07)]
SEEN_WITH = ((NEAR, 0.0, 26.0), (MIDDLE, 26.0, 95.0), (FAR, 95.0, 1e6))   # detail, and from and to how many metres off
BLUR_MPS = (12.0, 45.0)    # the marks on a wheel run together between these speeds [E]
_VERTEX = np.dtype([("at", "<f4", 3), ("normal", "<f4", 3), ("paint", "u1", 4)])


def car_tints(count: int, teams: bool) -> list[tuple[tuple, tuple]]:
    """(body, accent) colour of every car, 0..1."""
    if not teams:
        return [(COLOURS[i % len(COLOURS)], NO_ACCENT) for i in range(count)]
    scaled = lambda rgb: tuple(value / 255 for value in rgb)
    worn = badges(count)
    return [(scaled(worn[i % len(worn)].body), scaled(worn[i % len(worn)].accent)) for i in range(count)]


def car_models(tints, car, teams: bool) -> list[CarModel]:
    """One for each car. In a field of teams they carry emblem, number and name."""
    models = [CarModel(tint, car) for tint in tints]
    for c, model in enumerate(models):
        model.dress(c, len(models), teams)
    return models


@lru_cache(maxsize=1)
def _format() -> GeomVertexFormat:
    array = GeomVertexArrayFormat()
    array.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
    array.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CNormal)
    array.addColumn(InternalName.getColor(), 4, Geom.NTUint8, Geom.CColor)
    made = GeomVertexFormat()
    made.addArray(array)
    return GeomVertexFormat.registerFormat(made)


def solid_geom(solid) -> Geom:
    rows = np.zeros(len(solid.vertices), dtype=_VERTEX)
    rows["at"], rows["normal"] = solid.vertices, solid.normals
    rows["paint"][:, :2], rows["paint"][:, 2] = solid.paint[:, :2] + 0.25, np.clip(solid.paint[:, 2], 0, 1) * 255
    data = GeomVertexData("car", _format(), Geom.UHStatic)
    data.uncleanSetNumRows(len(rows))
    memoryview(data.modifyArray(0)).cast("B")[:] = rows.tobytes()
    triangles = GeomTriangles(Geom.UHStatic)
    triangles.setIndexType(Geom.NTUint32)
    corners = triangles.modifyVertices()
    corners.uncleanSetNumRows(solid.triangles.size)
    memoryview(corners).cast("B")[:] = solid.triangles.astype("<u4").tobytes()
    geom = Geom(data)
    geom.addPrimitive(triangles)
    return geom


def _node(name: str, solid, loose: bool = False) -> GeomNode:
    node = GeomNode(name)
    node.addGeom(solid_geom(solid))
    if loose:
        node.setBounds(OmniBoundingVolume())   # the shader puts the wheels on their hubs; the car's own bounds decide
    return node


@lru_cache(maxsize=2)
def _nodes(k: int) -> tuple[GeomNode, ...]:
    """The shell (0) or the running gear (1) in each detail, shared by all cars."""
    made = []
    for detail, _, _ in SEEN_WITH:
        made.append(_node(("shell", "wheels")[k], car_solids(detail)[k], loose=k == 1))
    return tuple(made)


def _hubs(places: np.ndarray) -> PTA_LVecBase4f:
    """As the shader takes them."""
    made = PTA_LVecBase4f.emptyArray(4)
    for k, place in enumerate(places):
        made[k] = LVecBase4f(*map(float, place), 0.0)
    return made


def _by_distance(parent: NodePath, k: int) -> NodePath:
    lod, share = LODNode("detail"), quality.current().car_detail
    path = parent.attachNewNode(lod)
    for node, (_, near, far) in zip(_nodes(k), SEEN_WITH):
        lod.addSwitch(far * share if far < 1e5 else far, near * share)
        path.attachNewNode(node)
    return path


def plain_model(solids, tints, hubs, length: float, width: float) -> CarModel:
    """A car of another shape, given as (shell, wheels) in its own size, such as the safety car."""
    return CarModel(tints, SimpleNamespace(length=length, width=width), solids, hubs)


class CarModel(Entity):
    def __init__(self, tints, car, solids=None, hubs=None):
        super().__init__(ignore=True)
        self.length, self.width, self.compound = car.length, car.width, None
        self.wheels: NodePath = self.attachNewNode("wheels")
        if solids is None:
            self.body = _by_distance(self, 0)
            _by_distance(self.wheels, 1)
        else:
            self.body = self.attachNewNode(_node("shell", solids[0]))
            self.wheels.attachNewNode(_node("wheels", solids[1], loose=True))
        self.fronts: list[NodePath] = []
        for hub in made_of.hubs()[:2] * stretch_of(car.length, car.width):   # where they stand and point, for whoever asks
            self.fronts.append(self.wheels.attachNewNode("hub"))
            self.fronts[-1].setPos(*hub)
        self._steer, self._turned, self._told = 0.0, np.zeros(4), None
        self.setShader(car_shader(), 5)
        self.setAttrib(CullFaceAttrib.make(CullFaceAttrib.MCullCounterClockwise))   # the viewer's axes are left-handed
        stretch = stretch_of(car.length, car.width) if solids is None else np.ones(3)
        self.setShaderInputs(stretch=tuple(map(float, stretch)), hubs=_hubs(made_of.hubs() if hubs is None else hubs), turned=LVecBase4f(0), moving=LVecBase4f(0), glow=LVecBase4f(0))
        self._paint(tints, 5 if solids is None else 6)
        if solids is not None:
            self.setShaderInput("sheet", sheet_texture(16)._texture)   # none of its zones is used

    def _paint(self, tints, pattern: int = 5, second: bool = False, team=(0.0, 1.0, 0.0), helmet=HELMETS[0]) -> None:
        vector = lambda rgb, last: LVecBase4f(*map(float, linear(rgb[:3])), float(last))
        self.setShaderInputs(body_rgb=vector(tints[0], pattern), accent_rgb=vector(tints[1], second), helmet_rgb=vector(helmet, 0),
                             ring_rgb=LVecBase4f(0), team=LVecBase4f(*team, 0.0))
        self._tints = tints

    def dress(self, c: int, n_cars: int, teams: bool) -> None:
        """As car `c` of a field."""
        helmet = HELMETS[(c * 3 + c // 8) % len(HELMETS)]
        if not teams:
            self._paint(self._tints, helmet=helmet)
            self.setShaderInput("sheet", sheet_texture(16)._texture)
            return
        worn = badges(n_cars)
        row = c % len(worn)
        self._paint(self._tints, PATTERNS.index(worn[row].pattern), c >= len(worn), (float(row), rows_in_sheet(n_cars), 1.0), helmet)
        self.setShaderInput("sheet", sheet_texture(n_cars)._texture)

    def fit(self, compound: int) -> None:
        """Tyres with the colour of this compound; -1 where the simulation has no compounds."""
        if compound == self.compound:
            return
        self.compound = compound
        rgb = style.TYRES[COMPOUND_NAMES[compound]][1][:3] if compound >= 0 else (0, 0, 0)
        self.setShaderInput("ring_rgb", LVecBase4f(*map(float, linear(rgb)), float(compound >= 0)))

    def pose(self, x, y, height, heading, climb, lean, steer) -> None:
        self.setPos(x, height, y)
        self.rotation = car_rotation(heading, climb, lean)
        if abs(steer - self._steer) > 1e-4:
            self._steer = float(steer)
            for pivot in self.fronts:
                pivot.setH(float(np.degrees(steer)))   # to the left is + for the simulation

    def live(self, speed: float, dt: float, flap: float = 0.0, nose_lost: float = 0.0, brakes=(0.0, 0.0), lamp: float = 0.0,
             beacon: float = 0.0) -> None:
        """What moves or shines on it. `flap` 0 shut .. 1 open, `brakes` 0 dark .. 1 white hot, front and rear."""
        self._turned = (self._turned + speed * dt / made_of.WHEEL_RADIUS_M) % (2 * np.pi)
        blur = float(np.clip((abs(speed) - BLUR_MPS[0]) / (BLUR_MPS[1] - BLUR_MPS[0]), 0, 1))
        self.setShaderInputs(turned=LVecBase4f(*map(float, self._turned)), moving=LVecBase4f(self._steer, float(flap), float(nose_lost), blur),
                             glow=LVecBase4f(float(brakes[0]), float(brakes[1]), float(lamp), float(beacon)))
