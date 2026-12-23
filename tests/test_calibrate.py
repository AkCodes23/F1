"""The grip fit, on made-up misses and laps whose answers are known."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.calibrate import DRIVER_LOSS, best_share, misses, straights, with_tyres
from f1sim.car.dynamic import DynamicCar
from f1sim.car.params import CARS
from f1sim.validate_car import PROPOSED
from f1sim.validate_traces import Trace

TRIED = np.array([0.75, 0.85, 1.0])


def lap_of(v, brake) -> Trace:
    s = 2.0 * np.arange(len(v))
    zero, unknown = np.zeros(len(v)), np.full(len(v), np.nan)
    return Trace(1.0, s / 50.0, s, v, zero, brake, unknown, s, zero, zero, unknown)


def test_the_best_share_is_where_the_misses_vanish_and_one_odd_corner_hardly_moves_it():
    missed = np.tile(-0.5 * np.log(TRIED / 0.9), (12, 1))
    odd = np.vstack([missed, np.full(3, 0.6)])
    assert best_share(TRIED, missed) == pytest.approx(0.9, abs=0.002)
    assert best_share(TRIED, odd) == pytest.approx(0.9, abs=0.02)


@pytest.mark.parametrize("missed", [np.zeros((4, 2)), np.zeros(3), np.full((4, 3), np.nan)])
def test_missing_results_are_refused(missed):
    with pytest.raises(ValueError):
        best_share(TRIED, missed)


def test_a_lap_that_beats_the_real_one_by_what_a_driver_loses_is_no_miss():
    ideal = {f"{what}, {band} corners": [(100.0, 100.0 * np.exp(gain * DRIVER_LOSS))]
             for what, gain in (("slowest km/h", 1), ("seconds", -1)) for band in ("slow", "medium", "fast")}
    assert misses(ideal) == pytest.approx(np.zeros(6))
    assert (misses(ideal | {"seconds, slow corners": [(1.0, 0.9)]})[3:] > -1e-9).all()  # too short a time counts as too much grip


def test_more_tyre_grip_turns_faster_but_brakes_and_drives_as_hard():
    start, v = CARS["f1-2025-calibrated"], np.arange(30.0, 80.0)
    car = with_tyres(0.95)
    assert (car.grip(50.0) > start.grip(50.0)) and car.mu_front == pytest.approx(0.95 * DynamicCar().mu_front)
    for what in ("stop", "launch"):
        ours, before = (replace(c, brake_force=1e9)._at(what, v) for c in (car, start))
        assert np.mean(ours / before) == pytest.approx(1.0, abs=0.005)


@pytest.mark.parametrize("share", [0.0, 2.0, np.nan])
def test_an_impossible_share_is_refused(share):
    with pytest.raises(ValueError):
        with_tyres(share)


def test_ends_of_straights_and_braking_points():
    v = np.interp(np.arange(1000), [0, 500, 560, 999], [40.0, 80.0, 30.0, 39.0])
    later = np.roll(v, 10)
    brakes = np.zeros(1000, bool)
    brakes[501:560] = True
    found = straights(lap_of(v, brakes), lap_of(later * 1.01, np.roll(brakes, 10)), 2000.0)
    assert found["end of straight km/h"] == [pytest.approx((288.0, 290.9), abs=0.1)]
    assert found["brakes later by m"] == [(0.0, 20.0)]


def test_the_proposed_values_are_those_of_the_calibrated_car_and_the_old_car_is_untouched():
    assert DynamicCar(**PROPOSED) == CARS["f1-2025-calibrated"]
    assert CARS["f1-2025"] == DynamicCar()
    assert (DynamicCar().mu_front, DynamicCar().mu_rear, DynamicCar().traction, DynamicCar().power) == (2.37, 2.58, 0.60, 555e3)
