"""Writes one circuit, with its surroundings and television camera posts, to a file Godot reads while running.

    python -m f1sim.viewer.godot_export Spielberg Spa          # into godot/circuits/

Why an own format and not glTF: glTF would need several hundred lines of descriptors here, and Godot would then
build the same ArrayMesh from it. This file is the arrays themselves, so the reader is 40 lines and no importer,
editor step or new dependency is involved.

File: magic "F1CG", uint32 version, uint32 length of the JSON, the JSON, then one block of numbers. The JSON says
for each part where its arrays start in that block: positions and normals (3 floats), colours (4 floats, sRGB),
uvs (2 floats, optional) and triangles (int32). All are little-endian and 32 bits wide.

Axes, the only place where meshes are converted. The simulator's ground is (x, y) with left turns positive, and
its meshes are stored as (x, up, y), which is a left-handed system. Godot is right-handed with Y up, so
    Godot (X, Y, Z) = (x, up, -y).
Godot's cars look along -Z, so a heading becomes rotation.y = heading - 90 degrees; nose up stays + about X, and
left side up becomes - about Z. Front faces are clockwise, so for a front face (a, b, c) the vector
(c - a) x (b - a) points at the viewer. godot/scripts/axes.gd does the same for cars.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from f1sim.track.mesh import MeshData, build_roadside, build_track_meshes, edge_heights

from .landscape import BARRIER_M, GROUND_TILE_M, STREET_BARRIER_M, build_landscape
from .shapes import SUN
from .terrain import Terrain, drawn_height
from .themes import PAVEMENT, THEMES

MAGIC, VERSION = b"F1CG", 1
FOLDER, SUFFIX = Path("godot/circuits"), ".f1circuit"
ASPHALT_TILE_M = 14.0
CAMERA_EVERY_M, CAMERA_UP_M = 320.0, 6.0
CAMERA_BEHIND_M = 2.0                 # behind the barrier, in front of the stands
LOOK_M = 60.0                         # stretch of road that decides on which side the outside is
RAISED = ("stands", "pits", "gantry", "barriers", "trees", "roofs", "bridge")


@dataclass(frozen=True)
class Surface:
    """A mesh in Godot's axes, ready to write."""
    name: str
    material: str          # chosen in godot/scripts/materials.gd
    vertices: np.ndarray
    normals: np.ndarray
    colors: np.ndarray
    triangles: np.ndarray
    uvs: np.ndarray | None = None


def to_godot(points: np.ndarray) -> np.ndarray:
    """(N, 3) mesh coordinates (x, up, y) in Godot's axes."""
    return np.asarray(points, dtype=float) * [1.0, 1.0, -1.0]


def pose_to_godot(x, y, height, heading, pitch, roll) -> tuple[np.ndarray, np.ndarray]:
    """(position, rotation) of a car, as axes.gd computes them; rotation is Godot's Euler angles in rad."""
    return np.array([x, height, -y]), np.array([pitch, heading - np.pi / 2, -roll])


def _towards_viewer(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Per triangle, a vector out of its front face, as long as twice its area."""
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    return np.cross(c - a, b - a)


def facing_up(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """The same triangles in the order that makes each visible from above."""
    down = _towards_viewer(vertices, triangles)[:, 1] < 0
    return np.where(down[:, None], triangles[:, [0, 2, 1]], triangles)


def vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Mean direction of the faces around each vertex, larger faces counting more."""
    face = np.repeat(_towards_viewer(vertices, triangles), 3, axis=0)
    total = np.column_stack([np.bincount(triangles.ravel(), face[:, k], len(vertices)) for k in range(3)])
    length = np.linalg.norm(total, axis=1, keepdims=True)
    return np.where(length > 1e-12, total / np.maximum(length, 1e-12), [0.0, 1.0, 0.0])


def surface(name: str, material: str, mesh: MeshData, uvs=None, ground: bool = False) -> Surface:
    """`ground`: seen from above only, so it is turned that way. Solids come in mixed order and are drawn two-sided."""
    vertices, triangles = to_godot(mesh.vertices), np.asarray(mesh.triangles)
    if ground:
        triangles = facing_up(vertices, triangles)
    return Surface(name, material, vertices, vertex_normals(vertices, triangles), np.asarray(mesh.colors), triangles, uvs)


def _road(track, h_left, h_right) -> Surface:
    """The asphalt, with its first station repeated at the end so that the texture closes without a seam."""
    closed = lambda a: np.concatenate([a, a[:1]])
    n = len(track.s) + 1
    along = np.append(track.s, track.length) * round(track.length / ASPHALT_TILE_M) / track.length
    edges = ((track.left, h_left), (track.right, h_right))
    vertices = np.vstack([np.column_stack([closed(e[:, 0]), closed(h), closed(e[:, 1])]) for e, h in edges])
    uvs = np.vstack([np.column_stack([np.full(n, side), along]) for side in (0.0, 1.0)])
    i = np.arange(n - 1)
    triangles = np.vstack([np.column_stack([i, i + 1, i + n]), np.column_stack([i + 1, i + 1 + n, i + n])])
    return surface("road", "asphalt", MeshData(vertices, triangles, np.ones((2 * n, 4))), uvs, ground=True)


def build_surfaces(road, terrain: Terrain) -> list[Surface]:
    """Everything that does not move. Tree shadows are left out: Godot casts real ones."""
    track = road.track
    height, _ = drawn_height(road)
    parts, paint = build_landscape(track, track.name), build_track_meshes(track, height, road.bank)
    ground = terrain.mesh
    made = [surface("terrain", "ground", ground, ground.vertices[:, [0, 2]] / GROUND_TILE_M, ground=True),
            _road(track, *edge_heights(track, height, road.bank))]
    made += [surface(name, "paint", paint[name], ground=True) for name in ("lines", "kerbs", "start")]
    made.append(surface("posts", "solid", build_roadside(track, height)["posts"]))
    made += [surface(name, "solid", terrain.raised(parts[name].mesh, parts[name].foot)) for name in RAISED]
    walls, hills = parts["walls"], parts["hills"].mesh
    made.append(surface("walls", "facade", terrain.raised(walls.mesh, walls.foot), walls.uvs * [1.0, -1.0]))  # v runs down
    made.append(surface("hills", "hills", MeshData(hills.vertices + [0, terrain.mean, 0], hills.triangles, hills.colors)))
    return [s for s in made if len(s.triangles)]


def camera_posts(track, height_at, street: bool) -> list[dict]:
    """Television cameras round the lap: behind the barrier, outside the bends, and never on another piece of road."""
    count = max(4, round(track.length / CAMERA_EVERY_M))
    setback = (STREET_BARRIER_M if street else BARRIER_M) + CAMERA_BEHIND_M
    posts = []
    for k, s in enumerate((np.arange(count) + 0.5) * track.length / count):
        near = np.abs((track.s - s + track.length / 2) % track.length - track.length / 2) < LOOK_M
        bend = float(track.curvature[near].mean())
        outside = (-1 if bend > 0 else 1) if abs(bend) > 1 / 1000 else (-1) ** k
        spot = next((p for side in (outside, -outside) if (p := _clear_spot(track, s, side, setback))), None)
        if spot:
            up = float(height_at(np.array([spot]))[0]) + CAMERA_UP_M
            posts.append({"s": float(s), "position": to_godot(np.array([[spot[0], up, spot[1]]]))[0].tolist()})
    return posts


def _clear_spot(track, s: float, side: int, setback: float) -> tuple[float, float] | None:
    right, left = track.widths_at(s)
    x, y, _ = track.pose_at(s, side * ((left if side > 0 else right) + setback))
    found = track.project(x, y)
    right, left = track.widths_at(found.s)
    gap = found.lateral - left if found.lateral > 0 else -found.lateral - right
    return (x, y) if gap > setback - 1.5 else None


def describe(road, terrain: Terrain, title: str) -> dict:
    track, theme = road.track, THEMES[road.track.name]
    low, high = track.centre.min(axis=0), track.centre.max(axis=0)
    middle = to_godot(np.array([[(low + high)[0] / 2, terrain.mean, (low + high)[1] / 2]]))[0]
    return {"track": track.name, "title": title, "length": track.length, "middle": middle.tolist(),
            "reach": float((high - low).max()) / 2, "towards_sun": to_godot(SUN[None])[0].tolist(),
            "horizon": theme.horizon, "zenith": theme.zenith, "clouds": theme.clouds,
            "cameras": camera_posts(track, terrain.at, theme.street)}


def write_circuit(path: Path, about: dict, surfaces: list[Surface]) -> None:
    """Written under another name first, so that a viewer never reads half a file."""
    blocks, listed, offset = [], [], 0
    for s in surfaces:
        arrays = {"positions": s.vertices, "normals": s.normals, "colors": s.colors, "uvs": s.uvs, "triangles": s.triangles}
        where = {}
        for name, values in arrays.items():
            if values is None:
                continue
            block = np.ascontiguousarray(values, dtype="<i4" if name == "triangles" else "<f4")
            where[name] = [offset, block.nbytes]
            blocks.append(block)
            offset += block.nbytes
        listed.append({"name": s.name, "material": s.material, **where})
    text = json.dumps({**about, "parts": listed}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as file:
        file.write(MAGIC + np.array([VERSION, len(text)], dtype="<u4").tobytes() + text)
        for block in blocks:
            file.write(block.tobytes())
    os.replace(partial, path)


def export_road(road, title: str, path: Path) -> None:
    theme = THEMES[road.track.name]
    terrain = Terrain(road, theme.grass, PAVEMENT if theme.street else None)
    write_circuit(path, describe(road, terrain, title), build_surfaces(road, terrain))
    _write_textures(path.parent)


def _write_textures(folder: Path) -> None:
    """The tiling pictures of the other viewer. Without Pillow, which comes with it, Godot draws plain colours."""
    try:
        from . import textures
    except ImportError:
        return
    for name in ("asphalt", "ground", "facade"):
        if not (folder / f"{name}.png").exists():
            getattr(textures, name)().save(folder / f"{name}.png")


def ensure_circuit(road, circuit: str, folder: Path) -> Path:
    """Export the circuit unless that was done before. Delete its file to have it made again."""
    path = Path(folder) / f"{circuit}{SUFFIX}"
    if not path.exists():
        print(f"exporting {circuit} for Godot, this takes a few seconds", flush=True)
        export_road(road, road.track.name, path)
    return path


def main() -> None:
    from f1sim.car.params import CARS
    from f1sim.track.road import circuits, load_road

    from .capture import circuit_id
    parser = argparse.ArgumentParser(description="Export circuits for the Godot viewer.")
    parser.add_argument("tracks", nargs="+", metavar="TRACK")
    parser.add_argument("--car", default="f1-2025", choices=list(CARS), help="the simple cars drive older, flat layouts")
    parser.add_argument("--out", type=Path, default=FOLDER)
    args = parser.parse_args()
    car = CARS[args.car]
    known = circuits(car)
    for name in args.tracks:
        if name not in known:
            parser.error(f"no circuit {name!r}; choose from {', '.join(known)}")
    for name in args.tracks:
        path = args.out / f"{circuit_id(name, bool(car.dynamic))}{SUFFIX}"
        export_road(load_road(name, car), known[name].title, path)
        print(f"{path}  {path.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
