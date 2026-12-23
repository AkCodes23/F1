"""The drawn pit area must lie under every car that stops, and nothing may stand in its way."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from f1sim.car.params import CARS
from f1sim.race.grid import CAR_LENGTH_M, CAR_WIDTH_M
from f1sim.race.pitlane import BOX_SPACING_M, BOX_TO_GARAGE_M, TEAMS, pit_lane
from f1sim.race.pitstops import BOX_TURN_M, PitStops
from f1sim.track.catalog_v2 import CIRCUITS
from f1sim.track.mesh import build_roadside, build_track_meshes
from f1sim.track.road import load_road
from f1sim.viewer.landscape import build_landscape
from f1sim.viewer.pit_area import clear_kerbs, clear_posts, graded, pit_area
from f1sim.viewer.terrain import Terrain, drawn_height

FROM_EDGE_M = 1.6  # a car that starts nearer to the far edge may put a wheel over it: its offset fades in a straight line
CAR = CARS["f1-2025"]


@pytest.fixture(scope="module", params=sorted(CIRCUITS))
def pits(request):
    road = load_road(request.param, CAR)
    return road, pit_area(road.track)


def corners(mesh):
    """(T, 3, 2) ground corners of each triangle."""
    return mesh.vertices[mesh.triangles][:, :, [0, 2]]


def inside(points, triangles):
    """Which points lie in any of the triangles, seen from above."""
    low, high = points.min(axis=0) - 1, points.max(axis=0) + 1
    near = (triangles.max(axis=1) > low).all(axis=1) & (triangles.min(axis=1) < high).all(axis=1)
    a, b, c = triangles[near].transpose(1, 0, 2)
    size = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    a, b, c = (p[np.abs(size) > 1e-6] for p in (a, b, c))  # walls seen from above have no area

    def cross(p, q, r):
        return (q[:, 0] - p[:, 0]) * (r[..., 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[..., 0] - p[:, 0])

    found = np.zeros(len(points), dtype=bool)
    for k in range(0, len(points), 500):
        p = points[k:k + 500, None]
        signs = np.stack([cross(a, b, p), cross(b, c, p), cross(c, a, p)])
        found[k:k + 500] = ((signs >= -1e-6).all(axis=0) | (signs <= 1e-6).all(axis=0)).any(axis=1)
    return found


def asphalt(road, area):
    """Triangles of the pit asphalt and of the circuit."""
    return np.vstack([corners(area.surface(road).mesh), corners(build_track_meshes(road.track)["road"])])


def stop_poses(track, lane):
    """(x, y, heading) of cars on their way, as PitStops moves them, from anywhere across the road at the entry."""
    right, left = track.widths_at(lane.entry_s)
    runs = [(0, lateral, np.arange(0, lane.fade + 5, 1.0)) for lateral in np.linspace(FROM_EDGE_M - right, left - FROM_EDGE_M, 4)]
    runs += [(team, None, lane.box_d[team] + np.arange(-BOX_TURN_M, BOX_TURN_M + 1)) for team in range(TEAMS)]
    runs.append((0, None, np.append(np.arange(0, lane.length, 2.0), lane.length)))
    poses = []
    for team, lateral, way in runs:
        join = np.zeros(3)
        if lateral is not None:
            join = np.subtract(track.pose_at(lane.entry_s, lateral), [float(v) for v in lane.pose_at(0.0)])
            join[2] = (join[2] + np.pi) % (2 * np.pi) - np.pi
        stops = SimpleNamespace(lane=lane, _join=join[None], _box=lambda c, team=team: team)
        poses += [PitStops._pose(stops, 0, float(d)) for d in way]
    return np.array(poses, dtype=float)


def car_outline(poses):
    """The four corners of each car and the middle of its sides."""
    x, y, heading = poses.T
    cos, sin = np.cos(heading), np.sin(heading)
    return np.vstack([np.column_stack([x + a * cos - b * sin, y + a * sin + b * cos])
                      for a in (-CAR_LENGTH_M / 2, 0, CAR_LENGTH_M / 2) for b in (-CAR_WIDTH_M / 2, CAR_WIDTH_M / 2)])


def test_cars_in_the_lane_stand_on_the_asphalt(pits):
    """The viewer draws a car at the height of the road at its place on the circuit, which is the lane's own there."""
    road, area = pits
    track, lane = road.track, area.lane
    spots = np.column_stack([lane.x, lane.y])
    apart = area._road.place(spots)[2] > 4.0  # nearer than this the lane merges with the road
    of_car = np.interp(lane.track_s % track.length, track.s, drawn_height(road)[0], period=track.length)
    lateral = np.array([track.project(x, y, hint_s=s).lateral for (x, y), s in zip(spots, lane.track_s % track.length)])
    of_car += lateral * np.interp(lane.track_s % track.length, track.s, np.tan(road.bank), period=track.length)
    assert np.abs(of_car - area.level(road, spots))[apart].max() < 0.1


def test_the_ground_beside_the_asphalt_has_no_holes(pits):
    """It is dug out under the asphalt only. Where the paving ends the hole showed.

    Not round the garages: their ground is levelled, and beyond it the natural slope goes on."""
    road, area = pits
    before = Terrain(road, (0.3, 0.5, 0.2))
    after, (low, high) = graded(before, area, road), (area._centre.min(axis=0) - 20, area._centre.max(axis=0) + 20)
    spots = np.stack(np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1])), axis=-1).reshape(-1, 2)
    beside = area.covers(spots, margin=15.0) & ~area.covers(spots, margin=0.3) & (area._road.place(spots)[2] > 0.5)
    along = area.place(spots)[0]
    beside &= (along < area.garages[0] - 15) | (along > area.garages[1] + 15)
    level, spots = area.level(road, spots[beside]), spots[beside]
    assert (level - after.at(spots) - np.maximum(level - before.at(spots), 0)).max() < 0.48  # one square metre at Yas Marina: 0.46


def test_garages_and_pit_wall_stand_a_metre_clear_of_every_road(pits):
    """By the width of the road on their own side of it."""
    road, area = pits
    track, spots = road.track, area.solids()[0].vertices[:, [0, 2]]
    i = cKDTree(track.centre).query(spots)[1]
    lateral = ((spots - track.centre[i]) * track.normal[i]).sum(axis=1)
    assert (np.abs(lateral) - np.where(lateral > 0, track.w_left[i], track.w_right[i])).min() > 1.0


def test_a_car_that_stops_is_on_asphalt_all_the_way(pits):
    road, area = pits
    outline = car_outline(stop_poses(road.track, area.lane))
    assert inside(outline, asphalt(road, area)).all()


def test_nothing_solid_stands_where_cars_stop(pits):
    road, area = pits
    outline = car_outline(stop_poses(road.track, area.lane))
    paved = corners(area.surface(road).mesh)
    parts = build_landscape(road.track, road.track.name)
    for name in ("pits", "barriers", "stands", "gantry", "walls", "trees"):
        mesh = parts[name].mesh
        base = mesh.vertices[mesh.triangles][:, :, 1].min(axis=1) < 2.0
        spots = corners(mesh)[base].reshape(-1, 2)
        assert not inside(outline, corners(mesh)[base]).any(), name
        if name != "pits":  # the wall and the garages stand on the asphalt, but not where cars drive
            assert not inside(spots, paved).any() or name == "gantry", name
    wall = parts["pits"].mesh.vertices
    wall = wall[wall[:, 1] < 2.0][:, [0, 2]]
    middle = np.array([p[:2] for p in stop_poses(road.track, area.lane)])
    assert np.hypot(*(wall[:, None] - middle[None, ::3]).transpose(2, 0, 1)).min() > 1.5


def test_kerb_posts_on_the_lane_are_taken_away(pits):
    road, area = pits
    posts = build_roadside(road.track, road.height)["posts"]
    kept = clear_posts(posts, area)
    assert 0 < len(kept.vertices) < len(posts.vertices) and kept.triangles.max() < len(kept.vertices)
    assert not inside(kept.vertices[:, [0, 2]], corners(area.surface(road).mesh)).any()


def test_kerbs_do_not_cross_the_entry_or_exit_road(pits):
    road, area = pits
    kerbs = build_track_meshes(road.track, road.height, road.bank)["kerbs"]
    kept = clear_kerbs(kerbs, area)
    assert 0 < len(kept.triangles) <= len(kerbs.triangles)
    assert not inside(corners(kept).mean(axis=1), corners(area.surface(road).mesh)).any()


def test_the_edge_of_the_asphalt_has_no_teeth(pits):
    """In the exit bend of Yas Marina it jumped between the road and the shoulder at every other metre."""
    _, area = pits
    for edge in (area.edge, area.outer):
        jumps = np.flatnonzero(np.abs(np.diff(edge)) > 4.0)
        there_and_back = np.sign(np.diff(edge)[jumps[1:]]) != np.sign(np.diff(edge)[jumps[:-1]])
        assert (there_and_back & (np.diff(jumps) < 8)).sum() < 2  # one is the tip of the paved wedge where a lane leaves the road


def test_the_asphalt_joins_the_road_without_a_gap_or_a_step(pits):
    road, area = pits
    mesh, n = area.surface(road).mesh, len(area.along)
    meets = area.joined & (area.outer - area.edge > 0.5)
    assert meets.sum() > 40
    rim = mesh.vertices[:n][meets]
    _, _, beyond = area._road.place(rim[:, [0, 2]])
    assert beyond.max() < 0 and beyond.min() > -1.0  # it reaches a little under the road
    s, lateral, _ = area._road.place(rim[:, [0, 2]])
    of_road = np.interp(s, road.track.s, drawn_height(road)[0] + 0.0, period=road.track.length)
    of_road += lateral * np.interp(s, road.track.s, np.tan(road.bank), period=road.track.length)
    assert np.abs(rim[:, 1] - of_road + 0.015).max() < 0.005


def test_the_ground_stays_under_the_asphalt(pits):
    road, area = pits
    terrain = graded(Terrain(road, (0.3, 0.5, 0.2)), area, road)
    mesh = area.surface(road).mesh
    share = np.random.default_rng(0).dirichlet([0.5] * 3, (20, len(mesh.triangles)))
    points = np.einsum("ktc,tcx->ktx", share, mesh.vertices[mesh.triangles]).reshape(-1, 3)
    above = points[:, 1] - terrain.at(points[:, [0, 2]])
    assert above.min() > 0.01
    assert np.isfinite(terrain.mesh.vertices).all() and len(terrain.mesh.colors) == len(terrain.mesh.vertices)


def test_every_team_has_a_box_and_a_garage_that_faces_it(pits):
    _, area = pits
    lane = area.lane
    assert area.garage.shape == (TEAMS, 2)
    ahead = np.column_stack([np.cos(lane.box_heading), np.sin(lane.box_heading)])
    out = lane.garage_side * np.column_stack([-ahead[:, 1], ahead[:, 0]])
    away = area.garage - np.column_stack([lane.box_x, lane.box_y])
    assert np.allclose((away * out).sum(axis=1), BOX_TO_GARAGE_M) and np.allclose((away * ahead).sum(axis=1), 0)
    assert np.abs(area.bay - BOX_SPACING_M).max() < 5


def test_paint_lies_just_above_the_asphalt_or_the_road(pits):
    road, area = pits
    paint = area.paint(road)
    assert inside(paint.vertices[:, [0, 2]], asphalt(road, area)).all()
    over = paint.vertices[:, 1] - area.level(road, paint.vertices[:, [0, 2]])
    assert 0.02 < over.min() and over.max() < 0.1


def test_a_circuit_without_room_for_a_lane_has_no_pit_area(monkeypatch):
    def refuse(track):
        raise ValueError("no room")
    monkeypatch.setattr("f1sim.viewer.pit_area.pit_lane", refuse)
    pit_area.cache_clear()
    road = load_road("Spa", CAR)
    assert pit_area(road.track) is None
    parts = build_landscape(road.track, "Spa")
    assert not len(parts["pits"].mesh.vertices) and len(parts["barriers"].mesh.vertices)
    terrain = Terrain(road, (0.3, 0.5, 0.2))
    assert graded(terrain, None, road) is terrain
    pit_area.cache_clear()
