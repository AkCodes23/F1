"""The ideal line with its speeds and braking points, and the braking points a driver really used."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.track.catalog import load_track
from f1sim.track.guide import braking_starts, compare_braking, first_presses, ideal_guide


@pytest.fixture(scope="module", params=["f1", "f1-2025"])
def monza(request):
    return ideal_guide(load_track("Monza"), CARS[request.param])


def test_monza_has_its_known_heavy_braking_zones(monza):
    """Both chicanes, Ascari and Parabolica: braking starts 60 to 250 m before the corner from high speed."""
    heavy = [z for z in monza.braking if z.speed_from - z.speed_to > 100 / 3.6]
    assert 3 <= len(heavy) <= 6
    first = heavy[0]
    assert 400 < first.start_s < 950 and first.speed_from > 310 / 3.6 and first.speed_to < 110 / 3.6


def test_zones_are_in_order_apart_and_really_slow_the_car(monza):
    starts = [z.start_s for z in monza.braking]
    assert starts == sorted(starts)
    for z in monza.braking:
        assert z.speed_from > z.speed_to and 5 < z.length < 400


def test_phase_marks_braking_only_inside_zones(monza):
    assert set(np.unique(monza.phase)) <= {-1, 0, 1}
    assert (monza.phase == -1).any() and (monza.phase == 1).mean() > 0.4


def test_driven_braking_points_are_where_the_pedal_goes_down():
    brake = np.array([0, 0, 60, 80, 0, 0, 5, 0, 0, 70, 70.0])
    distance = np.arange(11) * 10.0
    assert braking_starts(brake, distance).tolist() == [20.0, 90.0]


def test_a_short_release_is_not_a_second_braking_point():
    brake = np.array([0, 60, 0, 60, 60, 0, 0, 0, 0, 0, 0, 60.0])
    assert braking_starts(brake, np.arange(12) * 4.0).tolist() == [4.0, 44.0]


def test_only_the_first_press_of_a_corner_is_compared(monza):
    z = monza.braking[0]
    assert first_presses(monza, np.array([z.start_s + 5, z.start_s + 60, z.start_s + 1500])).tolist() == [True, False, True]


def test_difference_to_the_ideal_point_is_signed_and_wraps(monza):
    z = monza.braking[0]
    assert compare_braking(monza, z.start_s + 12) == pytest.approx(12)
    assert compare_braking(monza, z.start_s - 30) == pytest.approx(-30)
    middle = 0.5 * (monza.braking[-1].start_s + monza.track_length + z.start_s)
    assert compare_braking(monza, middle % monza.track_length) is None
