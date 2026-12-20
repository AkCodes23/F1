"""An open-wheel car built from simple solids. Axes: x right, y up, z forward."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from f1sim.track.mesh import MeshData, _merge

DARK, TYRE, RIM = (0.07, 0.07, 0.08), (0.045, 0.045, 0.05), (0.30, 0.30, 0.32)
HELMET, VISOR = (0.95, 0.85, 0.2), (0.05, 0.05, 0.07)
LIGHT = np.array([0.35, 0.85, -0.40]) / np.linalg.norm([0.35, 0.85, -0.40])
WHEEL_SIDES, TUBE_SIDES = 20, 6
WHEEL_RADIUS_M, FRONT_WIDE_M, REAR_WIDE_M = 0.34, 0.32, 0.38
FRONT_AXLE, REAR_AXLE = 0.33, -0.31  # share of the length, from the middle
BAND = (0.66, 0.80)                  # the coloured ring on a tyre's wall, in shares of its radius
PANELS = {  # blocks that carry decals: centre (x, y, z), size at the rear face (w, h), size at the front face (w, h), depth.
    # x and w in shares of the car's width, z and depth of its length, y and h in metres
    "nose": ((0, 0.33, 0.31), (0.28, 0.34), (0.11, 0.14), 0.28),
    "fin": ((0, 0.78, -0.20), (0.02, 0.22), (0.05, 0.26), 0.28),
    "cover": ((0, 0.56, -0.20), (0.06, 0.20), (0.18, 0.56), 0.30),     # of the engine
    "wing": ((0, 0.88, -0.46), (0.52, 0.06), (0.52, 0.04), 0.07),      # at the rear
    "sidepod": ((0.25, 0.34, -0.10), (0.14, 0.28), (0.22, 0.42), 0.30),
}


class CarParts(NamedTuple):
    body: MeshData           # everything but the wheels
    rear: MeshData           # both rear wheels, in place
    front: MeshData          # one front wheel around its own middle, for either side
    hubs: tuple[tuple[float, float, float], tuple[float, float, float]]  # where the front wheels go: left, right


def build_car_mesh(body, length: float = 5.6, width: float = 2.0, accent=None, band=None) -> MeshData:
    """The whole car as one mesh, scaled to its real length and width."""
    parts = build_car_parts(body, length, width, accent, band)
    return _merge([parts.body, parts.rear, *(_moved(parts.front, hub) for hub in parts.hubs)])


def build_car_parts(body, length: float = 5.6, width: float = 2.0, accent=None, band=None) -> CarParts:
    """`accent`: second colour of the team. `band`: colour of the tyre compound on the tyre walls."""
    accent = DARK if accent is None else accent
    solids = _shell(body, accent, length, width) + _halo(length, width) + _arms(length, width)
    rear = [_wheel(side * (width - REAR_WIDE_M) / 2, REAR_AXLE * length, REAR_WIDE_M, band) for side in (-1, 1)]
    front = _moved(_wheel(0.0, 0.0, FRONT_WIDE_M, band), (0, -WHEEL_RADIUS_M, 0))
    hubs = tuple((side * (width - FRONT_WIDE_M) / 2, WHEEL_RADIUS_M, FRONT_AXLE * length) for side in (-1, 1))
    return CarParts(_merge(solids), _merge(rear), front, hubs)


def panel(name: str, L: float, W: float, side: int = 1) -> tuple:
    """(centre, size at the rear, size at the front, depth) in metres, as `_block` takes them."""
    (x, y, z), (rear, rear_high), (front, front_high), depth = PANELS[name]
    return (side * x * W, y, z * L), (rear * W, rear_high), (front * W, front_high), depth * L


def _shell(body, accent, L: float, W: float) -> list[MeshData]:
    # centre (x, y, z), size at the rear face (w, h), size at the front face (w, h), depth
    parts = [
        _block((0, 0.10, -0.02 * L), (0.70 * W, 0.08), (0.45 * W, 0.08), 0.62 * L, DARK),       # floor
        _block((0, 0.36, 0.02 * L), (0.34 * W, 0.46), (0.30 * W, 0.40), 0.30 * L, body),        # tub
        _block(*panel("nose", L, W), body),
        _block((0, 0.515, 0.265 * L), (0.07 * W, 0.02), (0.05 * W, 0.02), 0.19 * L, accent),    # stripe on the nose
        _block((0, 0.595, 0.035 * L), (0.20 * W, 0.02), (0.17 * W, 0.02), 0.15 * L, VISOR),     # cockpit opening
        _block(*panel("fin", L, W), accent),
        _block(*panel("cover", L, W), body),
        _block((0, 0.78, -0.048 * L), (0.10 * W, 0.14), (0.09 * W, 0.12), 0.012 * L, VISOR),    # air intake
        _block((0, 0.66, 0.0), (0.12 * W, 0.22), (0.11 * W, 0.16), 0.045 * L, HELMET),
        _block((0, 0.67, 0.026 * L), (0.10 * W, 0.08), (0.09 * W, 0.06), 0.006 * L, VISOR),
        _block((0, 0.12, 0.47 * L), (0.94 * W, 0.04), (0.94 * W, 0.03), 0.06 * L, body),        # front wing
        _block((0, 0.19, 0.452 * L), (0.90 * W, 0.03), (0.90 * W, 0.02), 0.025 * L, accent),
        _block(*panel("wing", L, W), accent),
    ]
    for side in (-1, 1):
        parts += [
            _block(*panel("sidepod", L, W, side), body),
            _block((side * 0.26 * W, 0.64, -0.46 * L), (0.02, 0.56), (0.02, 0.56), 0.08 * L, DARK),          # wing ends
            _block((side * 0.465 * W, 0.20, 0.465 * L), (0.02, 0.22), (0.02, 0.16), 0.07 * L, accent),
            _block((side * 0.27 * W, 0.66, 0.085 * L), (0.075 * W, 0.05), (0.07 * W, 0.04), 0.012 * L, body),  # mirror
            _tube([(side * 0.15 * W, 0.56, 0.08 * L), (side * 0.25 * W, 0.65, 0.085 * L)], 0.012, DARK),
        ]
    return parts


def _halo(L: float, W: float) -> list[MeshData]:
    """The hoop around the driver's head and the pillar in front of it."""
    a = np.linspace(np.radians(200), np.radians(-20), 13)
    hoop = np.column_stack([0.135 * W * np.cos(a), 0.80 - 0.05 * np.maximum(np.sin(a), 0), -0.01 * L + 0.125 * L * np.sin(a)])
    feet = [(side * 0.14 * W, 0.58, -0.055 * L) for side in (-1, 1)]
    return [_tube([feet[0], *hoop, feet[1]], 0.028, DARK), _tube([hoop[6], (0, 0.56, 0.155 * L)], 0.022, DARK)]


def _arms(L: float, W: float) -> list[MeshData]:
    """Suspension, from the body to the wheels."""
    parts = []
    for side in (-1, 1):
        for z, inner, up in ((FRONT_AXLE * L, 0.07 * W, 0.40), (REAR_AXLE * L, 0.06 * W, 0.42)):
            hub = side * 0.36 * W
            parts += [_tube([(side * inner, up, z + reach), (hub, up + 0.06, z)], 0.016, DARK) for reach in (-0.28, 0.22)]
            parts.append(_tube([(side * inner, up - 0.17, z - 0.1), (hub, 0.22, z)], 0.016, DARK))
    return parts


def _moved(mesh: MeshData, by) -> MeshData:
    return MeshData(mesh.vertices + np.asarray(by), mesh.triangles, mesh.colors)


def brightness(normal: np.ndarray) -> float:
    """Of a face that looks along this unit vector, since the scene has no lights."""
    return (0.62 + 0.38 * max(0.0, float(normal @ LIGHT))) * 1.15


def _shaded(corners: np.ndarray, colour) -> MeshData:
    """One flat polygon with its brightness baked in."""
    normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    size = np.linalg.norm(normal)
    rgba = np.append(np.clip(np.array(colour[:3]) * brightness(normal / size if size else normal), 0, 1), 1.0)
    fan = [(0, i, i + 1) for i in range(1, len(corners) - 1)]
    return MeshData(corners, np.array(fan), np.tile(rgba, (len(corners), 1)))


def _block(centre, rear, front, depth, colour) -> MeshData:
    """A box whose front and rear faces may differ in size."""
    c = np.array(centre, dtype=float)

    def face(size, z):
        w, h = size[0] / 2, size[1] / 2
        return [c + (sx * w, sy * h, z) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    r, f = face(rear, -depth / 2), face(front, depth / 2)
    quads = [(f[0], f[1], f[2], f[3]), (r[1], r[0], r[3], r[2]), (r[0], f[0], f[3], r[3]),
             (f[1], r[1], r[2], f[2]), (r[3], f[3], f[2], r[2]), (r[0], r[1], f[1], f[0])]
    return _merge([_shaded(np.array(q), colour) for q in quads])


def _tube(path, radius: float, colour) -> MeshData:
    """A bent rod through the points of `path`."""
    path = np.array(path, dtype=float)
    ahead = np.gradient(path, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    across = np.cross(ahead, [0.0, 1.0, 0.001])
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    over = np.cross(across, ahead)
    a = np.linspace(0, 2 * np.pi, TUBE_SIDES, endpoint=False)
    rings = path[:, None] + radius * (np.cos(a)[None, :, None] * across[:, None] + np.sin(a)[None, :, None] * over[:, None])
    faces = [_shaded(np.array([rings[k, i], rings[k, i - 1], rings[k + 1, i - 1], rings[k + 1, i]]), colour)
             for k in range(len(path) - 1) for i in range(TUBE_SIDES)]
    return _merge(faces)


def _wheel(x, z, wide, band=None) -> MeshData:
    radius = WHEEL_RADIUS_M
    a = np.linspace(0, 2 * np.pi, WHEEL_SIDES, endpoint=False)
    ring = np.column_stack([np.zeros_like(a), radius + radius * np.sin(a), z + radius * np.cos(a)])
    inner, outer = ring + (x - wide / 2, 0, 0), ring + (x + wide / 2, 0, 0)
    hub = np.array([0, radius, z])
    parts = [_shaded(np.array([inner[i], outer[i], outer[i - 1], inner[i - 1]]), TYRE) for i in range(WHEEL_SIDES)]
    for edge, out in ((inner[::-1], -1), (outer, 1)):
        parts.append(_shaded(edge, TYRE))
        middle = hub + (x + out * wide / 2, 0, 0)
        at = lambda share, lift: middle + (edge - middle) * share + (out * lift, 0, 0)
        if band is not None:
            parts += [_shaded(at(BAND[1], 0.004), band), _shaded(at(BAND[0], 0.008), TYRE)]
        parts.append(_shaded(at(0.55, 0.012), RIM))
    return _merge(parts)
