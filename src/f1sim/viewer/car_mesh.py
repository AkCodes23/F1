"""The cars of car_body.py as the graphics library takes them, and plain coloured copies for what needs no moving parts.

Axes: x right, y up, z forward.
"""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from f1sim.track.mesh import MeshData, _merge

from . import car_body as made_of
from .car_body import FAR, FRONT_AXLE, FRONT_WIDE_M, MIDDLE, NEAR, REAR_AXLE, REAR_WIDE_M, WHEEL_RADIUS_M, Detail  # noqa: F401
from .car_open import openness
from .car_shape import Solid, join, mirrored, moved

DARK, TYRE, RIM = (0.07, 0.07, 0.08), (0.045, 0.045, 0.05), (0.30, 0.30, 0.32)
PLAIN = {made_of.TYRE: (0.13, 0.13, 0.135), made_of.RIM: (0.20, 0.20, 0.21), made_of.HELMET: (0.95, 0.85, 0.20), made_of.METAL: (0.5, 0.5, 0.5),
         made_of.CLOTH: (0.22, 0.22, 0.25), made_of.RAIN_LIGHT: (0.5, 0.05, 0.05), made_of.TAIL_LED: (0.5, 0.05, 0.05)}
BAND = (0.79, 0.87)     # the coloured ring on a tyre's wall, in shares of its radius


class CarParts(NamedTuple):
    body: MeshData           # everything but the wheels
    rear: MeshData           # both rear wheels, in place
    front: MeshData          # one front wheel around its own middle, for either side
    hubs: tuple[tuple[float, float, float], tuple[float, float, float]]  # where the front wheels go: left, right


def stretch_of(length: float, width: float) -> np.ndarray:
    return np.array([width / made_of.WIDTH_M, 1.0, length / made_of.LENGTH_M])


@lru_cache(maxsize=3)
def car_solids(detail: Detail) -> tuple[Solid, Solid]:
    """(shell, running gear), with the daylight that reaches each point."""
    shell, gear = made_of.shell(detail), made_of.running_gear(detail)
    rest, rest_gear = (shell, gear) if detail is MIDDLE else (made_of.shell(MIDDLE), made_of.running_gear(MIDDLE))
    whole = join([rest, in_place(rest_gear)])
    lit = lambda part, at: part._replace(paint=np.column_stack([part.paint[:, :2], np.sqrt(openness(
        whole.vertices, whole.normals, whole.triangles, at.vertices, at.normals))]))
    return lit(shell, shell), lit(gear, in_place(gear))


def in_place(gear: Solid) -> Solid:
    """The running gear with every wheel on its hub."""
    part = gear.paint[:, 1].astype(int)
    which = np.select([part <= 4, part <= 6], [part - 1, part - 5], part - 8)
    return gear._replace(vertices=gear.vertices + made_of.hubs()[which])


def coarse_car() -> tuple[np.ndarray, np.ndarray]:
    """(vertices, triangles) of a whole car for its shadow."""
    whole = join([made_of.shell(MIDDLE), in_place(made_of.running_gear(MIDDLE))])
    keep = ~np.isin(whole.paint[whole.triangles[:, 0], 0], (made_of.HOLE, made_of.GLOW, made_of.SCREEN, made_of.TAIL_LED))
    return whole.vertices, whole.triangles[keep]


def build_car_mesh(body, length: float = 5.6, width: float = 2.0, accent=None, band=None) -> MeshData:
    """The whole car as one mesh, scaled to its real length and width."""
    parts = build_car_parts(body, length, width, accent, band)
    return _merge([parts.body, parts.rear, *(_moved(parts.front, hub) for hub in parts.hubs)])


def build_car_parts(body, length: float = 5.6, width: float = 2.0, accent=None, band=None) -> CarParts:
    """In plain colours. `accent`: second colour of the team. `band`: colour of the tyre compound on the tyre walls."""
    stretch, hubs = stretch_of(length, width), made_of.hubs()
    shell = _plain(made_of.shell(MIDDLE), body, DARK if accent is None else accent)
    rear = [_moved(_wheel(0.0, 0.0, REAR_WIDE_M, band, side), hub - (0, WHEEL_RADIUS_M, 0)) for side, hub in zip((-1, 1), hubs[2:])]
    front = _moved(_wheel(0.0, 0.0, FRONT_WIDE_M, band), (0, -WHEEL_RADIUS_M, 0))
    scaled = lambda mesh: MeshData(mesh.vertices * stretch, mesh.triangles, mesh.colors)
    return CarParts(scaled(shell), scaled(_merge(rear)), front, tuple(tuple(map(float, hub * stretch)) for hub in hubs[:2]))


def _plain(part: Solid, body, accent) -> MeshData:
    kind = part.paint[:, 0].astype(int)
    colours = np.array([body[:3] if k == made_of.PAINT else accent[:3] if k == made_of.ACCENT else PLAIN.get(k, DARK) for k in range(17)])
    return MeshData(part.vertices, part.triangles, np.column_stack([colours[kind], np.ones(len(kind))]))


def _moved(mesh: MeshData, by) -> MeshData:
    return MeshData(mesh.vertices + np.asarray(by), mesh.triangles, mesh.colors)


def _wheel(x, z, wide, band=None, side: int = 0) -> MeshData:
    """A loose wheel that stands on the ground at x, z. `side`: where its outside is; 0 gives both sides a cover."""
    parts = [made_of.wheel(MIDDLE, wide)] if side >= 0 else [mirrored(made_of.wheel(MIDDLE, wide))]
    if side == 0:
        parts.append(mirrored(parts[0]))
    made = _plain(moved(join(parts), (x, WHEEL_RADIUS_M, z)), TYRE, RIM)
    if band is None:
        return made
    return _merge([made, *(_ring(x + way * (wide / 2 + 0.004), z, band) for way in ((-1, 1) if side == 0 else (side,)))])


def _ring(x: float, z: float, colour, sides: int = 24) -> MeshData:
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    points = np.vstack([np.column_stack([np.full(sides, x), WHEEL_RADIUS_M * (1 + r * np.sin(a)), z + WHEEL_RADIUS_M * r * np.cos(a)]) for r in BAND])
    i, j = np.arange(sides), (np.arange(sides) + 1) % sides
    return MeshData(points, np.vstack([np.column_stack([i, j, i + sides]), np.column_stack([j, j + sides, i + sides])]),
                    np.tile([*colour[:3], 1.0], (2 * sides, 1)))
