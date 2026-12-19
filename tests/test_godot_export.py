"""Axes, winding and the circuit file. The checks use Godot's conventions, but not Godot."""
import json

import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.track.road import load_road
from f1sim.viewer import godot_export as export
from f1sim.viewer.capture import Ground
from f1sim.viewer.terrain import Terrain
from f1sim.viewer.themes import THEMES

FLAT = ("terrain", "road", "lines", "kerbs", "start")


def euler_yxz(rotation):
    """Godot's Basis.from_euler with its default order."""
    (cx, cy, cz), (sx, sy, sz) = np.cos(rotation), np.sin(rotation)
    about_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    about_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    about_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return about_y @ about_x @ about_z


@pytest.fixture(scope="module")
def spielberg():
    road = load_road("Spielberg", CARS["f1-2025"])
    terrain = Terrain(road, THEMES["Spielberg"].grass)
    return road, terrain, {s.name: s for s in export.build_surfaces(road, terrain)}


def test_the_conversion_keeps_left_on_the_left():
    """Right-handed: X (east) x Y (up) must be Z (south), with the simulator's y (north) at -Z."""
    east, up, north = export.to_godot(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    np.testing.assert_allclose(np.cross(east, up), -north)


@pytest.mark.parametrize("heading", [0.0, 0.7, 2.5, -1.9])
def test_a_car_points_where_it_drives(heading):
    _, rotation = export.pose_to_godot(0, 0, 0, heading, 0.0, 0.0)
    forward = euler_yxz(rotation) @ [0, 0, -1]
    np.testing.assert_allclose(forward, export.to_godot([[np.cos(heading), 0, np.sin(heading)]])[0], atol=1e-12)


def test_nose_up_and_left_side_up_stay_so():
    _, rotation = export.pose_to_godot(0, 0, 0, 1.0, 0.1, 0.05)
    basis = euler_yxz(rotation)
    assert (basis @ [0, 0, -1])[1] > 0.09   # nose
    assert (basis @ [-1, 0, 0])[1] > 0.04   # left side


def test_a_clockwise_triangle_seen_from_above_faces_up():
    corners = np.array([[0.0, 0, 0], [1, 0, 0], [0, 0, 1]])  # the example in Godot's ArrayMesh tutorial, +Z towards the viewer
    clockwise, other = np.array([[0, 1, 2]]), np.array([[0, 2, 1]])
    assert export.facing_up(corners, clockwise).tolist() == clockwise.tolist()
    assert export.facing_up(corners, other).tolist() == clockwise.tolist()
    np.testing.assert_allclose(export.vertex_normals(corners, clockwise), [[0, 1, 0]] * 3)


@pytest.mark.parametrize("name", FLAT)
def test_the_ground_is_visible_from_above(spielberg, name):
    part = spielberg[2][name]
    a, b, c = (part.vertices[part.triangles[:, k]] for k in range(3))
    assert (np.cross(c - a, b - a)[:, 1] >= 0).all()
    assert (part.normals[:, 1] > 0).mean() > 0.999


def test_normals_have_length_one(spielberg):
    for part in spielberg[2].values():
        np.testing.assert_allclose(np.linalg.norm(part.normals, axis=1), 1.0, atol=1e-9)


def test_cars_stand_on_the_exported_road(spielberg):
    road, _, parts = spielberg
    track, edge = road.track, len(road.track.s) + 1
    left, right = parts["road"].vertices[:edge - 1], parts["road"].vertices[edge:-1]
    share = (track.w_left / (track.w_left + track.w_right))[:, None]
    centre = left + share * (right - left)
    height, _, _ = Ground(road).under(track.s, np.zeros(len(track.s)), np.zeros(len(track.s)))
    np.testing.assert_allclose(centre, np.column_stack([track.centre[:, 0], height, -track.centre[:, 1]]), atol=0.01)


def test_cameras_cover_the_lap_and_stand_off_every_road(spielberg):
    road, terrain, _ = spielberg
    posts = export.camera_posts(road.track, terrain.at, street=False)
    s = np.array([p["s"] for p in posts])
    assert np.diff(np.append(s, s[0] + road.track.length)).max() < 3 * export.CAMERA_EVERY_M
    for post in posts:
        x, _, z = post["position"]
        found = road.track.project(x, -z)
        right, left = road.track.widths_at(found.s)
        assert not -right - 10 < found.lateral < left + 10


def test_the_file_holds_what_was_written(spielberg, tmp_path):
    road, terrain, parts = spielberg
    path = tmp_path / "Spielberg-current.f1circuit"
    export.write_circuit(path, export.describe(road, terrain, "Red hills"), [parts["road"], parts["kerbs"]])
    data = path.read_bytes()
    version, text_bytes = np.frombuffer(data, "<u4", 2, 4)
    about, start = json.loads(data[12:12 + text_bytes]), 12 + int(text_bytes)
    assert data[:4] == export.MAGIC and version == export.VERSION and about["title"] == "Red hills"
    for listed in about["parts"]:
        part = parts[listed["name"]]
        read = lambda name, kind: np.frombuffer(data, kind, listed[name][1] // 4, start + listed[name][0])
        np.testing.assert_allclose(read("positions", "<f4").reshape(-1, 3), part.vertices, atol=1e-3)
        np.testing.assert_array_equal(read("triangles", "<i4").reshape(-1, 3), part.triangles)
        assert read("triangles", "<i4").max() < len(part.vertices)
        assert len(read("colors", "<f4")) == 4 * len(part.vertices)
    assert "uvs" in about["parts"][0] and "uvs" not in about["parts"][1]
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_an_exported_circuit_is_not_made_again(tmp_path):
    (tmp_path / "Spa-current.f1circuit").write_bytes(b"there")
    assert export.ensure_circuit(None, "Spa-current", tmp_path).read_bytes() == b"there"
