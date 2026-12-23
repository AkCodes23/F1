"""The road in the picture lies where the physics has it: the asphalt, the rubber on it, and the ground beside it."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.track.mesh import edge_heights
from f1sim.track.road import load_road
from f1sim.viewer.terrain import drawn_height

pytest.importorskip("ursina")


@pytest.fixture(scope="module", params=["Spielberg", "Spa", "Zandvoort"])
def road(request):
    return load_road(request.param, CARS["f1-2025"])


def physics_height(road, s, lateral):
    """As race.RaceView places a car."""
    track, (height, _) = road.track, drawn_height(road)
    at = lambda values: np.interp(s, track.s, values, period=track.length)
    return at(height) + lateral * at(np.tan(road.bank))


def test_drawn_heights_are_those_of_the_physics_except_at_a_bridge(road):
    """Only a crossing is lifted, for the eye."""
    height, _ = drawn_height(road)
    away = np.abs((height - height[0]) - (road.height - road.height[0]))
    assert np.median(away) < 0.01


def test_both_edges_of_the_asphalt_are_at_the_height_of_a_car_there(road):
    track, (height, _) = road.track, drawn_height(road)
    left, right = edge_heights(track, height, road.bank)
    assert np.abs(left - physics_height(road, track.s, track.w_left)).max() < 1e-6
    assert np.abs(right - physics_height(road, track.s, -track.w_right)).max() < 1e-6


def test_rubber_lies_on_the_asphalt_round_the_racing_line_and_not_beside_it(road):
    from types import SimpleNamespace as Some

    from f1sim.viewer.scenery import RUBBER_LIFT_M, RUBBER_WIDE_M, rubber_mesh
    track, (height, _) = road.track, drawn_height(road)
    offset = 0.2 * track.w_left * np.sin(track.s / 90.0)
    mesh, uvs = rubber_mesh(road, height, Some(station_s=track.s, offset=offset))
    n = len(track.s)
    points, i = mesh.vertices, np.tile(np.arange(n), 2)
    lateral = ((points[:, [0, 2]] - track.centre[i]) * track.normal[i]).sum(axis=1)
    assert (lateral <= track.w_left[i]).all() and (lateral >= -track.w_right[i]).all()
    assert np.abs(points[:, 1] - physics_height(road, track.s[i], lateral) - RUBBER_LIFT_M).max() < 1e-6
    middle = (lateral[:n] + lateral[n:]) / 2
    room = (offset + RUBBER_WIDE_M / 2 < track.w_left - 0.1) & (offset - RUBBER_WIDE_M / 2 > 0.1 - track.w_right)
    assert room.mean() > 0.9 and np.abs(middle - offset)[room].max() < 0.01 and np.abs(lateral[:n] - lateral[n:]).max() < RUBBER_WIDE_M + 1e-6
    assert len(uvs) == len(points) and set(np.unique(uvs[:, 0])) == {0.0, 1.0}
