"""The drawn car: sizes of the 2025 rules, surfaces that face outwards, parts that move, and marks on the right places."""
import numpy as np
import pytest

from f1sim.viewer import car_body as made_of
from f1sim.viewer.car_body import FAR, MIDDLE, NEAR
from f1sim.viewer.car_mesh import car_solids, coarse_car, in_place


@pytest.fixture(scope="module", params=[NEAR, MIDDLE, FAR], ids=["near", "middle", "far"])
def car(request):
    detail = request.param
    return detail, made_of.shell(detail), made_of.running_gear(detail)


def test_it_is_as_large_as_a_2025_car(car):
    _, shell, gear = car
    points = np.vstack([shell.vertices, in_place(gear).vertices])
    size = np.ptp(points, axis=0)
    assert 1.96 < size[0] <= 2.0 + 1e-6 and 5.4 < size[2] < 5.7 and 0.9 < points[:, 1].max() < 1.15
    assert points[:, 1].min() > -0.001                      # nothing below the road
    hubs = made_of.hubs()
    assert hubs[0, 2] - hubs[2, 2] == pytest.approx(3.6, abs=0.01) and hubs[0, 1] == pytest.approx(0.36)


def test_every_index_and_number_is_sound_and_normals_have_length_one(car):
    _, shell, gear = car
    for part in (shell, gear):
        assert part.triangles.min() >= 0 and part.triangles.max() < len(part.vertices)
        assert np.isfinite(part.vertices).all() and np.allclose(np.linalg.norm(part.normals, axis=1), 1, atol=1e-3)


def test_triangles_face_the_way_of_their_normals(car):
    """Else the graphics card would drop the outside and show the inside."""
    _, shell, gear = car
    for part in (shell, gear):
        a, b, c = (part.vertices[part.triangles[:, k]] for k in range(3))
        facing = np.cross(b - a, c - a)
        large = np.linalg.norm(facing, axis=1) > 1e-6
        agree = (facing * part.normals[part.triangles].mean(axis=1)).sum(axis=1)[large]
        same = max((agree > 0).mean(), (agree < 0).mean())
        assert same > 0.98


def test_both_sides_are_alike(car):
    _, shell, _ = car
    low, high = shell.vertices.min(axis=0), shell.vertices.max(axis=0)
    assert low[0] == pytest.approx(-high[0], abs=0.01)


def test_coarser_cars_have_fewer_triangles():
    count = [len(made_of.shell(d).triangles) + len(made_of.running_gear(d).triangles) for d in (NEAR, MIDDLE, FAR)]
    assert count[0] > 2 * count[1] > 4 * count[2] and count[0] < 45000


def test_all_the_parts_are_there():
    shell, gear = made_of.shell(NEAR), made_of.running_gear(NEAR)
    kinds, parts = set(shell.paint[:, 0].astype(int)), set(shell.paint[:, 1].astype(int))
    assert {made_of.PAINT, made_of.ACCENT, made_of.CARBON, made_of.HELMET, made_of.VISOR, made_of.RAIN_LIGHT, made_of.TAIL_LED} <= kinds
    assert {made_of.FLAP, made_of.NOSE, made_of.STEERING} <= parts
    assert {made_of.TYRE, made_of.RIM, made_of.GLOW} <= set(gear.paint[:, 0].astype(int))
    assert {1, 2, 3, 4} <= set(gear.paint[:, 1].astype(int))


def test_the_flap_is_the_upper_part_of_the_rear_wing():
    shell = made_of.shell(NEAR)
    flap = shell.vertices[shell.paint[:, 1] == made_of.FLAP]
    assert np.ptp(flap[:, 0]) > 0.9 and flap[:, 2].max() < -2.4 and flap[:, 1].min() > 0.8


def test_daylight_is_a_share_and_dark_under_the_floor():
    shell, _ = car_solids(MIDDLE)
    light = shell.paint[:, 2]
    assert (light >= 0).all() and (light <= 1.0001).all()
    top = (shell.normals[:, 1] > 0.8) & (shell.vertices[:, 1] > 0.6)
    under = (shell.normals[:, 1] < -0.8) & (shell.vertices[:, 1] < 0.12)
    assert light[top].mean() > light[under].mean() + 0.1


def test_the_shadow_is_that_of_the_same_car():
    vertices, triangles = coarse_car()
    assert np.ptp(vertices[np.unique(triangles)], axis=0)[2] > 5.4


def test_emblems_and_numbers_lie_on_the_body_and_read_from_outside():
    from f1sim.viewer.decals import SIDE, TOP, ZONES, corners
    points = made_of.shell(NEAR).vertices
    for zone in ZONES:
        across, up = (2, 1) if zone.face == SIDE else (0, 2) if zone.face == TOP else (0, 1)
        inside = ((points[:, across] > min(zone.across) - 0.15) & (points[:, across] < max(zone.across) + 0.15)
                  & (points[:, up] > min(zone.up) - 0.15) & (points[:, up] < max(zone.up) + 0.15))
        assert inside.any(), zone
        if zone.face == SIDE:      # the front of the car is on the reader's right on the right side, else on the left
            right, left = corners(zone, 1), corners(zone, -1)
            assert right[1][0] > right[0][0] and left[1][0] < left[0][0]
