"""Building blocks of the cars: lofted bodies, wings swept along a path, turned solids and bent rods. Pure numpy.

Axes are the car's: x right, y up, z forward, metres. Every surface has smooth normals; edges are sharp where two
solids meet. `paint` holds what the shader needs to know of a point, see car_paint.py.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Solid(NamedTuple):
    vertices: np.ndarray   # (N, 3)
    normals: np.ndarray    # (N, 3), outwards
    triangles: np.ndarray  # (T, 3), anticlockwise seen from outside in this left-handed world
    paint: np.ndarray      # (N, 3): material, part, daylight that reaches it 0..1


def solid(vertices, normals, triangles, material: int, part: int = 0) -> Solid:
    n = len(vertices)
    return Solid(np.asarray(vertices, float), np.asarray(normals, float), np.asarray(triangles, int),
                 np.column_stack([np.full(n, material), np.full(n, part), np.ones(n)]).astype(float))


def join(parts: list[Solid]) -> Solid:
    starts = np.cumsum([0] + [len(p.vertices) for p in parts[:-1]])
    return Solid(np.vstack([p.vertices for p in parts]), np.vstack([p.normals for p in parts]),
                 np.vstack([p.triangles + at for p, at in zip(parts, starts)]), np.vstack([p.paint for p in parts]))


def moved(part: Solid, by) -> Solid:
    return part._replace(vertices=part.vertices + np.asarray(by, float))


def mirrored(part: Solid) -> Solid:
    """The same on the other side of the car."""
    flip = np.array([-1.0, 1.0, 1.0])
    return part._replace(vertices=part.vertices * flip, normals=part.normals * flip, triangles=part.triangles[:, ::-1])


def on_part(part: Solid, number: int) -> Solid:
    paint = part.paint.copy()
    paint[:, 1] = number
    return part._replace(paint=paint)


def smooth(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Unit normals of a mesh, weighted by area. Points in the same place share theirs."""
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    _, same = np.unique(np.round(vertices, 5), axis=0, return_inverse=True)
    same = same.ravel()
    total = np.zeros((same.max() + 1, 3))
    for k in range(3):
        np.add.at(total, same[triangles[:, k]], face)
    normals = total[same]
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def loft(rings: np.ndarray, material: int, part: int = 0, caps: tuple[bool, bool] = (True, True)) -> Solid:
    """A closed skin over (K, M, 3) rings of points."""
    rings = np.asarray(rings, float)
    k, m = rings.shape[:2]
    points = rings.reshape(-1, 3)
    i = (np.arange(k - 1)[:, None] * m + np.arange(m)).ravel()
    j = (np.arange(k - 1)[:, None] * m + (np.arange(m) + 1) % m).ravel()
    triangles = np.vstack([np.column_stack([i, j, i + m]), np.column_stack([j, j + m, i + m])])
    outward = _outward(points, triangles, np.repeat(rings.mean(axis=1), m, axis=0))
    if not outward:
        triangles = triangles[:, ::-1]
    parts = [solid(points, smooth(points, triangles), triangles, material, part)]
    for end, wanted, inside in ((0, caps[0], 1), (k - 1, caps[1], k - 2)):
        if wanted and np.ptp(rings[end], axis=0).max() > 1e-4:
            parts.append(_cap(rings[end], rings[end].mean(axis=0) - rings[inside].mean(axis=0), material, part))
    return join(parts)


def _outward(points, triangles, middles) -> bool:
    a, b, c = (points[triangles[:, k]] for k in range(3))
    away = (a + b + c) / 3 - middles[triangles[:, 0]]
    return float((np.cross(b - a, c - a) * away).sum()) > 0


def _cap(ring: np.ndarray, way: np.ndarray, material: int, part: int) -> Solid:
    m = len(ring)
    fan = np.column_stack([np.full(m, m), np.arange(m), (np.arange(m) + 1) % m])
    points = np.vstack([ring, ring.mean(axis=0)])
    normal = np.cross(points[fan[:, 1]] - points[m], points[fan[:, 2]] - points[m]).sum(axis=0)
    normal /= max(np.linalg.norm(normal), 1e-12)
    if normal @ way < 0:
        fan, normal = fan[:, ::-1], -normal
    return solid(points, np.tile(normal, (m + 1, 1)), fan, material, part)


def oval(count: int, power_up, power_down=None) -> np.ndarray:
    """(M, 2) unit superellipse: power 2 is round, more is squarer. The upper and lower half may differ."""
    a = np.linspace(0, 2 * np.pi, count, endpoint=False) + np.pi / count
    power = np.where(np.sin(a) >= 0, power_up, power_up if power_down is None else power_down)
    bend = lambda v: np.sign(v) * np.abs(v) ** (2 / power)
    return np.column_stack([bend(np.cos(a)), bend(np.sin(a))])


def curve(at, keys, values, steep: bool = False) -> np.ndarray:
    """Smooth values between keys (rising), without overshoot. (len(at),) or (len(at), columns)."""
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(np.asarray(keys, float), np.asarray(values, float), axis=0)(np.clip(at, keys[0], keys[-1]))


def body(stations, count: int, along: int, material: int, part: int = 0, caps=(True, True)) -> Solid:
    """`stations`: rows (z, middle x, middle y, half width, up, down, power up, power down), z rising; smooth between."""
    rows = np.asarray(stations, float)
    share = np.linspace(0, 1, along)
    # as many rings near each given station as between any two others
    z = np.interp(share, np.linspace(0, 1, len(rows)), rows[:, 0])
    x, y, half, up, down, power_up, power_down = curve(z, rows[:, 0], rows[:, 1:]).T
    rings = []
    for k in range(along):
        shape = oval(count, power_up[k], power_down[k])
        rings.append(np.column_stack([x[k] + half[k] * shape[:, 0],
                                      y[k] + np.where(shape[:, 1] >= 0, up[k], down[k]) * shape[:, 1], np.full(count, z[k])]))
    return loft(np.array(rings), material, part, caps)


def foil(count: int, thick: float = 0.10, camber: float = 0.08) -> np.ndarray:
    """(M, 2) closed wing section with chord 1: (behind the leading edge, up). A wing on a car pushes down, so its
    hollow side is on top."""
    half = count // 2
    c = (1 - np.cos(np.linspace(0, np.pi, half + 1))) / 2
    t = 5 * thick * (0.2969 * np.sqrt(c) - 0.1260 * c - 0.3516 * c**2 + 0.2843 * c**3 - 0.1036 * c**4) + 0.004
    line = -4 * camber * c * (1 - c)
    return np.vstack([np.column_stack([c, line + t]), np.column_stack([c, line - t])[-2:0:-1]])


def wing(places, count: int, along: int, material: int, part: int = 0, thick: float = 0.10, camber: float = 0.08) -> Solid:
    """A wing along a path. `places`: rows (x, y, z of the leading edge, chord, degrees nose down, degrees that the section
    leans out of upright), one per support point of the path."""
    rows = np.asarray(places, float)
    share = np.linspace(0, 1, along)
    x, y, z, chord, tip, lean = curve(share, np.linspace(0, 1, len(rows)), rows).T
    shape, rings = foil(count, thick, camber), []
    for k in range(along):
        a, b = np.radians(tip[k]), np.radians(lean[k])
        back = chord[k] * (shape[:, 0] * np.cos(a) + shape[:, 1] * np.sin(a))
        up = chord[k] * (shape[:, 0] * np.sin(a) + shape[:, 1] * np.cos(a))
        rings.append(np.column_stack([x[k] - up * np.sin(b), y[k] + up * np.cos(b), z[k] - back]))
    return loft(np.array(rings), material, part)


def plate(outline, x, thick: float, material: int, part: int = 0) -> Solid:
    """A flat panel that stands along the car: (M, 2) corners (z, y), convex. `x` one value or one per corner."""
    outline = np.asarray(outline, float)
    x = np.broadcast_to(np.asarray(x, float), len(outline))
    ring = lambda side: np.column_stack([x + side * thick / 2, outline[:, 1], outline[:, 0]])
    return flat_edges(np.array([ring(-1), ring(1)]), material, part)


def flat_edges(rings: np.ndarray, material: int, part: int = 0) -> Solid:
    """Like loft, but every side is flat with sharp edges between them."""
    k, m = rings.shape[:2]
    made = []
    for a in range(k - 1):
        for i in range(m):
            j = (i + 1) % m
            quad = np.array([rings[a, i], rings[a, j], rings[a + 1, j], rings[a + 1, i]])
            made.append(_cap(quad, quad.mean(axis=0) - rings.reshape(-1, 3).mean(axis=0), material, part))
    made += [_cap(rings[0], rings[0].mean(axis=0) - rings[-1].mean(axis=0), material, part),
             _cap(rings[-1], rings[-1].mean(axis=0) - rings[0].mean(axis=0), material, part)]
    return join(made)


def box(centre, size, material: int, part: int = 0, front: float = 1.0) -> Solid:
    """`front`: how large its front face is, as a share of the rear one."""
    c, (w, h, d) = np.asarray(centre, float), np.asarray(size, float) / 2
    ring = lambda z, s: c + np.array([(-w * s, -h * s, z), (w * s, -h * s, z), (w * s, h * s, z), (-w * s, h * s, z)])
    return flat_edges(np.array([ring(-d, 1.0), ring(d, front)]), material, part)


def rod(path, across: float, high: float, sides: int, material: int, part: int = 0, chord=(0.0, 0.0, 1.0)) -> Solid:
    """A bent rod through the points of `path`: oval, `across` metres along `chord` and `high` the other way (radii)."""
    path = np.asarray(path, float)
    ahead = np.gradient(path, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    first = np.asarray(chord, float) - (ahead @ np.asarray(chord, float))[:, None] * ahead
    first /= np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-9)
    second = np.cross(ahead, first)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rings = path[:, None] + across * np.cos(a)[None, :, None] * first[:, None] + high * np.sin(a)[None, :, None] * second[:, None]
    return loft(rings, material, part)


def turned(profile, sides: int, material: int, part: int = 0) -> Solid:
    """Turned round the x axis from (x, radius) pairs; each pair of equal points in a row makes a sharp edge."""
    profile = np.asarray(profile, float)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    sharp = np.flatnonzero(np.abs(np.diff(profile, axis=0)).max(axis=1) < 1e-9) + 1
    made = []
    for run in np.split(profile, sharp):
        if len(run) < 2:
            continue
        rings = np.stack([np.column_stack([np.full(sides, x), r * np.sin(a), r * np.cos(a)]) for x, r in run])
        k = len(run)
        slope = np.gradient(run, axis=0)
        n = np.column_stack([-slope[:, 1], slope[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        normals = np.stack([np.column_stack([np.full(sides, nx), nr * np.sin(a), nr * np.cos(a)]) for nx, nr in n])
        i = (np.arange(k - 1)[:, None] * sides + np.arange(sides)).ravel()
        j = (np.arange(k - 1)[:, None] * sides + (np.arange(sides) + 1) % sides).ravel()
        triangles = np.vstack([np.column_stack([i, j, i + sides]), np.column_stack([j, j + sides, i + sides])])
        points, normals = rings.reshape(-1, 3), normals.reshape(-1, 3)
        p, q, r = (points[triangles[:, c]] for c in range(3))
        if (np.cross(q - p, r - p) * normals[triangles[:, 0]]).sum() < 0:
            triangles = triangles[:, ::-1]
        made.append(solid(points, normals, triangles, material, part))
    return join(made)
