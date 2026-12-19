"""The drawn ground must meet the road everywhere and never cover it."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.track.road import load_road
from f1sim.viewer.landscape import build_landscape
from f1sim.viewer.terrain import Terrain, drawn_height

CAR = CARS["f1-2025"]


@pytest.fixture(scope="module", params=["Spa", "Suzuka", "Monaco", "Jeddah"])
def ground(request):
    road = load_road(request.param, CAR)
    return road, Terrain(road, (0.3, 0.5, 0.2))


def test_ground_meets_both_edges_of_the_road(ground):
    road, terrain = ground
    height, lift = drawn_height(road)
    for edge, side in ((road.track.left, road.track.w_left), (road.track.right, -road.track.w_right)):
        gap = height - lift + side * np.tan(road.bank) - terrain.at(edge)
        assert np.percentile(np.abs(gap), 99) < 0.4
        assert np.median(np.abs(gap)) < 0.06


def test_ground_never_pokes_through_the_road(ground):
    road, terrain = ground
    height, _ = drawn_height(road)
    for share in (-0.6, 0.0, 0.6):
        width = np.where(share > 0, road.track.w_left, road.track.w_right)
        points = road.track.centre + road.track.normal * (share * width)[:, None]
        over = terrain.at(points) - (height + share * width * np.tan(road.bank))
        assert (over < 0.0).mean() > 0.995


def test_ground_is_finite_far_away_and_has_no_cliffs(ground):
    road, terrain = ground
    far = road.track.centre[::50] + 3000
    assert np.isfinite(terrain.at(far)).all()
    assert np.abs(terrain.at(far) - road.height.mean()).max() < 15


def test_buildings_stay_upright_on_a_slope(ground):
    road, terrain = ground
    walls = build_landscape(road.track, road.track.name)["walls"]
    top = walls.mesh.vertices[:, 1] > 0
    lifted = terrain.raised(walls.mesh, walls.foot).vertices[:, 1] - walls.mesh.vertices[:, 1]
    faces = lifted.reshape(-1, 4)[:, 2:]          # the two upper corners of each wall
    assert top.reshape(-1, 4)[:, 2:].all() and np.allclose(faces[:, 0], faces[:, 1])


def test_only_the_bridge_is_lifted_off_the_ground():
    road = load_road("Suzuka", CAR)
    height, lift = drawn_height(road)
    assert 4 < lift.max() < 10 and (lift > 0.1).mean() < 0.12
    assert not drawn_height(load_road("Spa", CAR))[1].any()
    flat, lift = drawn_height(load_road("Suzuka", CARS["f1"]))
    assert np.allclose(flat, lift)  # the old flat circuits get their bridge only
