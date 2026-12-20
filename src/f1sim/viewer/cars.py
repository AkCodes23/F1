"""The cars in the picture: bodies in their team's colours, tyres marked by compound, and front wheels that steer."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from panda3d.core import GeomNode, GeomTriangles, NodePath
from ursina import Entity, color

from . import style
from .cameras import car_rotation
from .car_mesh import build_car_parts
from .decals import attach_decals
from .liveries import badges
from .pages import COMPOUND_NAMES
from .widgets import make_geom

# For sessions that are not races, whose cars are not in teams
COLOURS = [(0.85, 0.10, 0.10), (0.95, 0.55, 0.05), (0.95, 0.85, 0.15), (0.10, 0.65, 0.35),
           (0.10, 0.45, 0.90), (0.60, 0.25, 0.80), (0.95, 0.50, 0.70), (0.90, 0.92, 0.95)]
NO_ACCENT = (0.07, 0.07, 0.08)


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
    if teams:
        for c, model in enumerate(models):
            attach_decals(model, c, len(models), car.length, car.width)
    return models


def _geom_node(mesh, name: str) -> GeomNode:
    node = GeomNode(name)
    node.addGeom(make_geom(mesh.vertices, mesh.colors, mesh.triangles, GeomTriangles))
    return node


@lru_cache(maxsize=64)
def _wheels(compound: int, length: float, width: float):
    """(rear axle, front wheel, hubs): the same for every car on these tyres."""
    band = style.TYRES[COMPOUND_NAMES[compound]][1] if compound >= 0 else None
    parts = build_car_parts((1, 1, 1), length, width, band=band)
    return _geom_node(parts.rear, "rear wheels"), _geom_node(parts.front, "front wheel"), parts.hubs


class CarModel(Entity):
    def __init__(self, tints, car):
        super().__init__(ignore=True, double_sided=True)
        self.length, self.width, self.compound = car.length, car.width, None
        self.shader = Entity.default_shader
        self.setTwoSided(True)
        self.attachNewNode(_geom_node(build_car_parts(tints[0], car.length, car.width, tints[1]).body, "body"))
        self.wheels: NodePath | None = None
        self.fronts: list[NodePath] = []
        self._steer = None
        Entity(parent=self, model="quad", texture="radial_gradient", color=color.rgba(0, 0, 0, 0.75), rotation_x=90, ignore=True,
               y=0.06, scale=(car.width * 1.7, car.length * 1.35))  # soft shadow, grounds the car on the road

    def fit(self, compound: int) -> None:
        """Wheels with the colour of this compound; -1 where the simulation has no compounds."""
        if compound == self.compound:
            return
        self.compound, self._steer = compound, None
        if self.wheels:
            self.wheels.removeNode()
        rear, front, hubs = _wheels(compound, self.length, self.width)
        self.wheels = self.attachNewNode("wheels")
        self.wheels.attachNewNode(rear)
        self.fronts = []
        for hub in hubs:
            pivot = self.wheels.attachNewNode("hub")
            pivot.setPos(*hub)
            pivot.attachNewNode(front)
            self.fronts.append(pivot)

    def pose(self, x, y, height, heading, climb, lean, steer) -> None:
        self.setPos(x, height, y)
        self.rotation = car_rotation(heading, climb, lean)
        turned = -round(float(np.degrees(steer)), 1)  # to the left is + for the simulation
        if turned != self._steer:
            self._steer = turned
            for pivot in self.fronts:
                pivot.setH(-turned)
