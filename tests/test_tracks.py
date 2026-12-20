"""Acceptance tests for step 1: real circuits, boundaries, off-track and lap progress."""
import subprocess
import sys

import numpy as np
import pytest

from f1sim.track.catalog import CIRCUITS, load_track
from f1sim.track.mesh import (LINE_LIFT_M, build_brake_boards, build_drs_lines, build_grid_boxes, build_rubber_groove,
                              build_track_meshes, find_crossings, visual_height)
from f1sim.track.model import Track
from f1sim.track.progress import LapProgress

ALL = sorted(CIRCUITS)


def circle(radius=100.0, n=200, width=5.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([radius * np.cos(a), radius * np.sin(a)])
    w = np.full(n, width)
    return Track.from_centreline("circle", pts, w, w)


@pytest.fixture(scope="module", params=ALL)
def track(request):
    return load_track(request.param)


def test_catalogue_holds_the_twelve_agreed_circuits():
    assert set(ALL) == {
        "Monza", "Silverstone", "Spa", "Suzuka", "Melbourne", "Catalunya",
        "Budapest", "Spielberg", "Sakhir", "YasMarina", "Montreal", "Austin"}


def test_length_is_within_two_percent_of_official(track):
    official = CIRCUITS[track.name].official_length_m
    assert abs(track.length / official - 1) < 0.02


def test_unknown_circuit_is_rejected_with_the_valid_names():
    with pytest.raises(KeyError, match="Monza"):
        load_track("Monaco")


def test_bad_centreline_is_rejected():
    with pytest.raises(ValueError):
        Track.from_centreline("bad", np.full((10, 2), np.nan), np.ones(10), np.ones(10))


def test_circle_geometry_matches_theory():
    t = circle()
    assert t.length == pytest.approx(2 * np.pi * 100, rel=1e-3)
    assert np.allclose(t.curvature, 0.01, rtol=1e-2)  # positive = left turn
    assert np.allclose(np.hypot(*t.left.T), 95, atol=0.05)  # CCW: left is inside
    assert np.allclose(np.hypot(*t.right.T), 105, atol=0.05)


def test_lateral_offset_sign_and_off_track_on_circle():
    t = circle()
    inside, outside = t.project(97, 0), t.project(104, 0)
    assert inside.lateral == pytest.approx(3, abs=0.05) and inside.on_track
    assert outside.lateral == pytest.approx(-4, abs=0.05) and outside.on_track
    assert not t.project(94, 0).on_track
    assert not t.project(106, 0).on_track


def test_projection_recovers_points_placed_by_arc_length(track):
    for s in np.linspace(0, track.length, 60, endpoint=False):
        x, y, _ = track.pose_at(s, lateral=1.0)
        p = track.project(x, y, hint_s=s)
        assert abs(track.wrap_delta(p.s - s)) < 0.5
        assert p.lateral == pytest.approx(1.0, abs=0.1)
        assert p.on_track


def test_just_inside_boundary_is_on_and_just_outside_is_off(track):
    for s in np.linspace(0, track.length, 60, endpoint=False):
        right, left = track.widths_at(s)
        for lateral, expected in [(left - .3, True), (left + .3, False),
                                  (-right + .3, True), (-right - .3, False)]:
            x, y, _ = track.pose_at(s, lateral)
            # A hairpin inner edge can be nearer a neighbouring station; widths are similar there.
            assert track.project(x, y, hint_s=s).on_track is expected, (s, lateral)


def test_boundaries_never_fold_back(track):
    for edge in (track.left, track.right):
        step = np.roll(edge, -1, axis=0) - edge
        assert (np.einsum("ij,ij->i", step, track.tangent) > 0).all()


def test_driving_one_lap_advances_monotonically_and_counts_once(track):
    x, y, _ = track.pose_at(0)
    progress = LapProgress(track, x, y)
    totals = []
    for s in np.arange(2.0, track.length + 20, 2.0):  # ~ 300 km/h at 40 Hz
        x, y, _ = track.pose_at(s % track.length)
        progress.update(x, y)
        totals.append(progress.distance)
    assert (np.diff(totals) > 0).all()
    assert progress.laps == 1


def test_crossing_the_line_back_and_forth_does_not_farm_laps():
    t = circle()
    progress = LapProgress(t, *t.pose_at(-8)[:2])  # grid slot behind the line
    for s in [0, 5, -5, 5, -5, 5]:
        progress.update(*t.pose_at(s)[:2])
    assert progress.laps == 0
    assert progress.distance == pytest.approx(5, abs=0.1)


def test_only_suzuka_crosses_itself(track):
    assert len(find_crossings(track)) == (1 if track.name == "Suzuka" else 0)


def test_suzuka_bridge_separates_the_two_roads():
    t = load_track("Suzuka")
    lower, upper = find_crossings(t)[0]
    h = visual_height(t)
    assert abs(np.interp(upper, t.s, h) - np.interp(lower, t.s, h)) > 5


def test_meshes_are_valid_and_road_faces_up(track):
    meshes = build_track_meshes(track)
    assert {"road", "lines", "kerbs", "start"} <= set(meshes)
    for m in meshes.values():
        assert np.isfinite(m.vertices).all()
        assert len(m.colors) == len(m.vertices)
        assert m.triangles.min() >= 0 and m.triangles.max() < len(m.vertices)
    road = meshes["road"]
    a, b, c = (road.vertices[road.triangles[:, i]] for i in range(3))
    # Viewer axes are (x, up, y); consistent winding means no flipped or degenerate face.
    ny = np.cross(b - a, c - a)[:, 1]
    assert (ny > 0).all() or (ny < 0).all()


def test_core_does_not_import_the_viewer():
    code = "import sys, f1sim.track.catalog, f1sim.track.mesh; assert 'ursina' not in sys.modules and 'panda3d' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("lateral", [0, 3, -3])
def test_spawn_on_suzuka_crossover_stays_on_the_requested_road(lateral):
    t = load_track("Suzuka")
    for road in find_crossings(t)[0]:
        x, y, _ = t.pose_at(road, lateral)
        progress = LapProgress(t, x, y, spawn_s=road)
        assert abs(t.wrap_delta(progress.projection.s - road)) < 0.5
        assert progress.projection.lateral == pytest.approx(lateral, abs=0.1)


@pytest.mark.parametrize("fraction", [0.0, 0.25, 0.49, 0.51, 0.75, 0.999])
def test_lap_one_is_line_to_line_wherever_the_car_spawns(fraction):
    t = load_track("Suzuka")
    start = fraction * t.length
    progress = LapProgress(t, *t.pose_at(start)[:2], spawn_s=start)
    to_line = (t.length - start) % t.length
    for driven in np.arange(2.0, to_line + 2 * t.length + 10, 2.0):
        progress.update(*t.pose_at(start + driven)[:2])
        expected = max(0, int((driven - to_line) // t.length))
        near_line = abs(t.wrap_delta(driven - to_line)) < 1
        assert near_line or progress.laps == expected, driven
        assert progress.travelled == pytest.approx(driven, abs=0.5)
    assert progress.laps == 2


@pytest.mark.parametrize("jump", [60, 150, 400, -60, -150])
def test_projection_survives_a_jump_beyond_the_search_window(jump):
    t = load_track("Monza")
    x, y, _ = t.pose_at(100 + jump, lateral=2)
    p = t.project(x, y, hint_s=100)
    assert abs(t.wrap_delta(p.s - (100 + jump))) < 0.5
    assert p.lateral == pytest.approx(2, abs=0.1)


def test_width_is_trimmed_only_on_the_inside_of_an_impossibly_tight_corner():
    t = circle(radius=10, width=15)
    assert (t.w_left < 10).all()          # inside edge cannot pass the corner centre
    assert np.allclose(t.w_right, 15)     # outside untouched


def test_roadside_detail_gives_motion_cues_and_never_stands_on_the_road(track):
    from f1sim.track.mesh import build_roadside
    roadside = build_roadside(track)
    assert len(np.unique(roadside["verge"].colors, axis=0)) == 2     # alternating bands
    posts = roadside["posts"].vertices
    assert len(posts) > 100
    for x, _, y in posts[::16]:
        assert not track.project(x, y).on_track


def _assert_valid_mesh(mesh, allow_empty=False):
    assert mesh.vertices.ndim == 2 and mesh.vertices.shape[1] == 3
    assert mesh.triangles.ndim == 2 and mesh.triangles.shape[1] == 3
    assert mesh.colors.ndim == 2 and mesh.colors.shape[1] == 4
    assert len(mesh.colors) == len(mesh.vertices)
    if not len(mesh.vertices):
        assert allow_empty and len(mesh.triangles) == 0
        return
    assert np.isfinite(mesh.vertices).all()
    assert np.isfinite(mesh.colors).all()
    assert ((mesh.colors >= 0.0) & (mesh.colors <= 1.0)).all()
    assert mesh.triangles.min() >= 0 and mesh.triangles.max() < len(mesh.vertices)


def test_grid_boxes_are_valid_and_on_the_road(track):
    boxes = build_grid_boxes(track, cars=16)
    _assert_valid_mesh(boxes)
    assert len(boxes.vertices) == 16 * 12  # 3 quads per U-bracket
    assert len(boxes.triangles) == 16 * 6
    assert np.allclose(boxes.colors[:, :3], 0.93, atol=0.05)
    h = visual_height(track)
    for x, y, z in boxes.vertices:
        p = track.project(x, z)
        assert p.on_track
        expected_y = float(np.interp(p.s, track.s, h, period=track.length)) + 2 * LINE_LIFT_M
        assert y == pytest.approx(expected_y, abs=0.05)


def test_rubber_groove_is_valid_dark_and_between_asphalt_and_lines(track):
    groove = build_rubber_groove(track)
    _assert_valid_mesh(groove)
    assert np.allclose(groove.colors, (0.12, 0.12, 0.13, 1.0))
    n = len(track.s)
    assert len(groove.vertices) == 2 * n
    left_v, right_v = groove.vertices[:n], groove.vertices[n:]
    widths = np.hypot(left_v[:, 0] - right_v[:, 0], left_v[:, 2] - right_v[:, 2])
    assert widths.min() > 1.0 and widths.max() <= 3.5
    h = visual_height(track)
    lift_l = left_v[:, 1] - h
    lift_r = right_v[:, 1] - h
    assert np.allclose(lift_l, 0.02, atol=1e-6)
    assert np.allclose(lift_r, 0.02, atol=1e-6)
    assert (lift_l < LINE_LIFT_M).all()
    if (np.abs(track.curvature) < 1 / 500).any() and (np.abs(track.curvature) > 1 / 90).any():
        assert widths[np.abs(track.curvature) > 1 / 90].mean() > widths[np.abs(track.curvature) < 1 / 500].mean()


def test_drs_lines_handle_zones_and_empty_zones(track):
    empty = build_drs_lines(track, ())
    _assert_valid_mesh(empty, allow_empty=True)
    assert len(empty.vertices) == 0

    lines = build_drs_lines(track, ((100.0, 500.0),))
    _assert_valid_mesh(lines)
    assert len(lines.vertices) > 0
    unique_rgb = np.unique(np.round(lines.colors[:, :3], 2), axis=0)
    assert any(rgb[1] > rgb[0] and rgb[1] > rgb[2] for rgb in unique_rgb)  # green
    assert any(np.allclose(rgb, 0.93, atol=0.05) for rgb in unique_rgb)     # white
    h = visual_height(track)
    for x, y, z in lines.vertices:
        p = track.project(x, z)
        expected_y = float(np.interp(p.s, track.s, h, period=track.length)) + LINE_LIFT_M
        assert y == pytest.approx(expected_y, abs=0.05)


def test_brake_boards_stand_beside_road_before_heavy_corners(track):
    boards = build_brake_boards(track)
    _assert_valid_mesh(boards)
    assert len(boards.vertices) > 0
    h = visual_height(track)
    for x, y, z in boards.vertices:
        p = track.project(x, z)
        assert not p.on_track
        ground = float(np.interp(p.s, track.s, h, period=track.length))
        assert y >= ground - 0.05  # small allowance for Suzuka bridge ramp slope between s_board and corner projection
    assert boards.vertices[:, 1].max() > 1.0  # tall enough to hold 0.8 m board on posts


def test_brake_boards_empty_on_constant_curvature_circle():
    assert len(build_brake_boards(circle(radius=80.0)).vertices) == 0
