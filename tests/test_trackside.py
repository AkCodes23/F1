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
        ground = parts[part].mesh.vertices[::5, [0, 2]]
        beyond, i = lateral(track, ground)
        fence = np.where(beyond > 0, distances[i, LEFT], distances[i, RIGHT]) + FENCE_BACK_M
        # the nearest station's figure is not quite that of the place, and the pits move the barrier
        assert (np.abs(beyond) > fence + BEHIND_FENCE_M - 3.0).mean() > 0.99, part
