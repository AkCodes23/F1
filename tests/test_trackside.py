"""Barriers stand where data/runoff puts them; catch fences and boards go with them; nothing else stands in front."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from f1sim.car.params import CARS
from f1sim.track.catalog import load_track
from f1sim.track.road import load_road
from f1sim.track.runoff import LEFT, RIGHT, load_runoff
from f1sim.viewer.landscape import BARRIER_M, BEHIND_FENCE_M, _Site, build_landscape
from f1sim.viewer.liveries import LIVERIES
from f1sim.viewer.pit_area import pit_area
from f1sim.viewer.trackside import (BOARD_STATIONS, BOARDS, FENCE_BACK_M, SMOOTH_STATIONS, barrier_distances, board_texture,
                                    boards, fence_texture, sides)

CAR = CARS["f1-2025"]


def lateral(track, points):
    """Signed metres beyond the edge of the nearest station: + left of the road, - right of it, 0 on the edge."""
    i = cKDTree(track.centre).query(points)[1]
    side = ((points - track.centre[i]) * track.normal[i]).sum(axis=1)
    return np.sign(side) * (np.abs(side) - np.where(side > 0, track.w_left[i], track.w_right[i])), i


@pytest.fixture(scope="module")
def silverstone():
    track = load_road("Silverstone", CAR).track
    area = pit_area(track)
    return track, area, sides(track, _Site(track).gap, BARRIER_M, area)


def test_the_barrier_follows_the_data_where_it_is_steady(silverstone):
    """Averaged over a few stations only; away from the pits it stands where the data says."""
    track, _, (left, right) = silverstone
    data = load_runoff(track).barrier
    half = SMOOTH_STATIONS // 2
    for column, side in ((LEFT, left), (RIGHT, right)):
        steady = np.ones(len(data), dtype=bool)
        for shift in range(-half, half + 1):
            steady &= np.roll(data[:, column], shift) == data[:, column]
        assert steady.mean() > 0.3
        assert (np.abs(side.away[steady] - data[steady, column]) < 0.01).mean() > 0.9


def test_a_layout_without_data_keeps_the_fixed_distance(monkeypatch):
    track = load_track("Monza")
    monkeypatch.setattr("f1sim.viewer.trackside.load_runoff", lambda track: None)
    assert np.array_equal(barrier_distances(track, BARRIER_M), np.full((len(track.s), 2), BARRIER_M))


def test_fences_and_boards_stand_beside_the_barrier_on_its_own_side(silverstone):
    track, _, _ = silverstone
    parts = build_landscape(track, "Silverstone")
    for name in ("fences", "boards"):
        ground = parts[name].mesh.vertices[:, [0, 2]]
        assert len(ground) and len(parts[name].uvs) == len(ground)
        assert np.abs(lateral(track, ground)[0]).min() > 1.0, name


def test_board_words_read_from_left_to_right_on_both_sides(silverstone):
    """Seen from the road, the left barrier runs left to right and the right one right to left; the words must not mirror."""
    track, _, (left, right) = silverstone
    nothing = replace(left, keep=np.zeros_like(left.keep))
    for pair, way in (((left, nothing), 1), ((nothing, right), -1)):
        mesh, uvs = boards(pair)
        quad = mesh.vertices.reshape(-1, 4, 3)[:, :2][:, :, [0, 2]]          # the two lower corners, in travel order
        u = uvs.reshape(-1, 4, 2)[:, :2, 0]
        forward = track.tangent[cKDTree(track.centre).query(quad[:, 0])[1]]
        assert (((quad[:, 1] - quad[:, 0]) * forward).sum(axis=1) > 0).mean() > 0.95
        assert ((u[:, 1] - u[:, 0]) * way > 0).all()


def test_boards_are_generic_and_fill_the_texture():
    words = {w for w, *_ in BOARDS}
    teams = {livery.team.upper() for livery in LIVERIES}
    assert not words & teams
    assert board_texture().size == (1024, 128 * len(BOARDS))
    alpha = np.asarray(fence_texture())[..., 3]
    assert 0.02 < (alpha > 128).mean() < 0.3  # thin wire, mostly holes


def test_a_board_is_whole(silverstone):
    _, _, (left, _) = silverstone
    mesh, uvs = boards((left, left))
    assert len(mesh.vertices) % (4 * BOARD_STATIONS) == 0
    assert uvs[:, 0].min() == 0 and uvs[:, 0].max() == 1


@pytest.mark.parametrize("name", ["Silverstone", "Austin", "Spa"])
def test_trees_and_stands_stand_behind_the_catch_fence(name):
    track = load_road(name, CAR).track
    parts = build_landscape(track, name)
    distances = barrier_distances(track, BARRIER_M)
    for part in ("trees", "stands"):
        ground = (parts[part].mesh.vertices[:, [0, 2]] if parts[part].foot is None else parts[part].foot)[::5]  # trunks: branches may reach over
        beyond, i = lateral(track, ground)
        fence = np.where(beyond > 0, distances[i, LEFT], distances[i, RIGHT]) + FENCE_BACK_M
        # the nearest station's figure is not quite that of the place, and the pits move the barrier
        assert (np.abs(beyond) > fence + BEHIND_FENCE_M - 3.0).mean() > 0.99, part


def test_drs_zones_helper_handles_empty_normal_and_wrapping_masks():
    from types import SimpleNamespace
    from f1sim.viewer.scenery import _drs_zones

    s = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    make = lambda mask: SimpleNamespace(track=SimpleNamespace(s=s), drs=np.array(mask, dtype=bool))
    assert _drs_zones(make([False] * 6)) == ()
    assert _drs_zones(make([True] * 6)) == ()
    assert _drs_zones(make([False, True, True, False, True, False])) == ((10.0, 30.0), (40.0, 50.0))
    assert _drs_zones(make([True, True, False, False, True, True])) == ((40.0, 20.0),)


def test_draw_track_wires_detail_meshes_and_skips_empty(monkeypatch):
    from types import SimpleNamespace
    from f1sim.viewer import scenery

    assert scenery.PAINT_OFFSETS == {"groove": 1, "lines": 2, "kerbs": 2, "drs": 2, "start": 3, "grid": 3}

    calls = []

    class FakeEntity:
        def __init__(self, tag, depth_offset, data):
            self.tag, self.depth_offset, self.data = tag, depth_offset, data
            self.model, self.texture = SimpleNamespace(hasTexture=lambda: False), None
            self.inputs = {}
            self.transparency = self.color_scale = self.depth_write = None

        def set_shader_input(self, name, value): self.inputs[name] = value
        def setBin(self, *args): pass
        def setDepthTest(self, *args): pass
        def setDepthWrite(self, flag): self.depth_write = flag
        def setTransparency(self, mode): self.transparency = mode
        def setColorScale(self, *args): self.color_scale = args

    def fake_to_entity(data, depth_offset=0, uvs=None, **options):
        entity = FakeEntity(options.get("name", ""), depth_offset, data)
        calls.append(entity)
        return entity

    monkeypatch.setattr(scenery, "to_entity", fake_to_entity)
    monkeypatch.setattr(scenery, "_sky", lambda *a, **k: FakeEntity("sky", 0, None))
    monkeypatch.setattr(scenery, "_road", lambda *a, **k: FakeEntity("road", 0, None))
    monkeypatch.setattr(scenery, "_texture", lambda kind: kind)
    monkeypatch.setattr(scenery, "_trackside", lambda *a, **k: [])
    monkeypatch.setattr(scenery, "_pits", lambda *a, **k: [])
    monkeypatch.setattr(scenery, "_signs", lambda *a, **k: [])
    monkeypatch.setattr(scenery, "set_haze", lambda on: None)
    monkeypatch.setattr(scenery, "window", SimpleNamespace(color=None))
    monkeypatch.setattr(scenery, "scene", SimpleNamespace(fog_color=None))

    recorded = {}
    def wrap_builder(name, fn):
        def inner(*args, **kwargs):
            out = fn(*args, **kwargs)
            recorded[name] = out
            return out
        return inner

    monkeypatch.setattr(scenery, "build_grid_boxes", wrap_builder("grid", scenery.build_grid_boxes))
    monkeypatch.setattr(scenery, "build_rubber_groove", wrap_builder("groove", scenery.build_rubber_groove))
    monkeypatch.setattr(scenery, "build_drs_lines", wrap_builder("drs", scenery.build_drs_lines))
    monkeypatch.setattr(scenery, "build_brake_boards", wrap_builder("brake_boards", scenery.build_brake_boards))

    # 1. Track with DRS zones (calibrated car)
    road_drs = load_road("Monza", CARS["f1-2025-calibrated"])
    scenery.draw_track(road_drs, n_cars=16)
    assert recorded["groove"].vertices.shape[0] > 0
    assert recorded["drs"].vertices.shape[0] > 0
    assert recorded["grid"].vertices.shape[0] > 0
    assert recorded["brake_boards"].vertices.shape[0] > 0
    groove_ent = next(e for e in calls if e.data is recorded["groove"])
    drs_ent = next(e for e in calls if e.data is recorded["drs"])
    grid_ent = next(e for e in calls if e.data is recorded["grid"])
    boards_ent = next(e for e in calls if e.data is recorded["brake_boards"])
    assert groove_ent.depth_offset == 1 and groove_ent.depth_write is False and groove_ent.transparency is not None
    assert drs_ent.depth_offset == 2
    assert grid_ent.depth_offset == 3
    assert boards_ent.depth_offset == 0

    # 2. Track without DRS zones: empty DRS mesh is skipped cleanly
    from f1sim.track.road import flattened
    calls.clear()
    recorded.clear()
    road_flat = flattened(road_drs)
    scenery.draw_track(road_flat, n_cars=16)
    assert len(recorded["drs"].vertices) == 0
    assert all(e.data is not recorded["drs"] for e in calls)
    assert any(e.data is recorded["grid"] for e in calls)
    assert any(e.data is recorded["groove"] for e in calls)
    assert any(e.data is recorded["brake_boards"] for e in calls)

