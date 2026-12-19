"""Acceptance tests for step 1: real circuits, boundaries, off-track and lap progress."""
import subprocess
import sys

import numpy as np
import pytest

from f1sim.track.catalog import CIRCUITS, load_track
from f1sim.track.mesh import build_track_meshes, find_crossings, visual_height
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
