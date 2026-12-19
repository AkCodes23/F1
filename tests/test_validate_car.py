"""The car check, on made-up laps whose answers are known, and on what its report must not get wrong."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.car.dynamic import GRAVITY, DynamicCar
from f1sim.validate_car import (CHECK, FITTED_ON, GROUPS, PROPOSED, TrialCar, changed, changes, corner_pairs, group_of,
                                matched, path_curvature, pull, signals, standing_figures, summarise)
from f1sim.validate_traces import Trace

RADIUS = 200.0


def lap_with(t, v, throttle=100.0, brake=False) -> Trace:
    """A lap with the given speeds, driven round a circle."""
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
    unknown = np.full(len(t), np.nan)
    return Trace(float(t[-1]), t, s, v, np.full(len(t), throttle), np.full(len(t), brake), unknown,
                 RADIUS * np.cos(s / RADIUS), RADIUS * np.sin(s / RADIUS), np.zeros(len(t)), unknown)


@pytest.mark.parametrize("gap", [0.05, 0.25])
def test_an_even_stop_is_timed_right_at_either_sample_rate(gap):
    t = np.arange(0, 2.01, gap)
    ((_, seconds, metres),) = changes(lap_with(t, 80 - 20 * t), 260, 160)
    assert seconds == pytest.approx((260 - 160) / 3.6 / 20, abs=0.02)
    assert metres == pytest.approx(((260 / 3.6) ** 2 - (160 / 3.6) ** 2) / 40, rel=0.02)


def test_speeding_up_is_timed_and_an_interrupted_change_is_not_counted():
    t = np.arange(0, 4.01, 0.25)
    assert changes(lap_with(t, 20 + 10 * t), 90, 140)[0][1] == pytest.approx(50 / 36, abs=0.01)
    lifted = np.where(t < 1.5, 20 + 10 * t, 5 + 10 * t)  # drops by 15 m/s halfway
    assert len(changes(lap_with(t, lifted), 90, 140)) == 1  # only the second, whole run
    assert changes(lap_with(t, 20 + 2 * t), 90, 140) == []


def test_events_are_paired_by_place_and_used_once():
    real, ours = [(100.0, 1.0, 1.0), (900.0, 1.0, 1.0)], [(880.0, 2.0, 2.0), (5000.0, 3.0, 3.0)]
    assert matched(real, ours) == [(real[1], ours[0])]
    assert len(matched([real[1], real[1]], ours)) == 1


def test_acceleration_is_measured_with_the_hill_taken_out():
    t = np.arange(0, 6.01, 0.25)
    lap, flat = lap_with(t, 50 + 3 * t), np.zeros(len(t))
    straight = replace(lap, x=lap.s, y=flat)
    level = signals(straight, flat.astype(bool), flat)
    uphill = signals(straight, flat.astype(bool), flat + 0.05)
    assert pull(level, (180, 260), False) == pytest.approx(3.0, abs=0.01)
    assert pull(uphill, (180, 260), False) == pytest.approx(3.0 + GRAVITY * np.sin(0.05), abs=0.01)
    assert np.isnan(pull(level, (180, 260), True))  # the flap was never open


def test_cornering_comes_from_the_driven_path():
    t = np.arange(0, 20.01, 0.25)
    grid, bend = path_curvature(lap_with(t, np.full(len(t), 40.0)))
    inside = (grid > 100) & (grid < grid[-1] - 100)
    assert np.median(bend[inside]) == pytest.approx(1 / RADIUS, rel=0.03)


def test_corner_speeds_are_sorted_into_bands():
    t = np.arange(0, 60.01, 0.25)
    real = lap_with(t, 60 - 35 * np.exp(-(((t - 20) / 2) ** 2)) - 20 * np.exp(-(((t - 40) / 2) ** 2)))
    pairs = corner_pairs(real, replace(real, v=real.v * 1.1), real.s[-1])
    assert [len(pairs[f"slowest km/h, {b} corners"]) for b in ("slow", "medium", "fast")] == [1, 1, 0]
    slow, fast = pairs["slowest km/h, slow corners"][0], pairs["seconds, slow corners"][0]
    assert slow[0] == pytest.approx(90, abs=3) and slow[1] == pytest.approx(1.1 * slow[0])
    assert fast[1] == pytest.approx(fast[0] / 1.1)


def test_fit_and_check_circuits_are_kept_apart():
    assert not set(FITTED_ON) & set(CHECK)
    assert {group_of(c) for c in FITTED_ON} == {"fit"} and {group_of(c) for c in CHECK} == {"check"}
    table = summarise({"Monza": {"x": [(1.0, 2.0), (1.0, 4.0)]}, "Suzuka": {"x": [(1.0, 0.0)]}, "Spa": {"x": []}})
    assert list(table["x"]) == ["fit", "check"] and set(table["x"]) <= set(GROUPS)
    assert table["x"]["fit"]["bias"] == 2.0 and table["x"]["fit"]["pairs"] == 2 and table["x"]["fit"]["laps"] == 1
    assert np.isnan(table["x"]["check"]["error"])


def test_the_trial_car_is_the_same_car_until_a_value_changes():
    car, trial, v = DynamicCar(), TrialCar(), np.array([20.0, 50.0, 80.0])
    assert np.array_equal(car.array(), trial.array())
    assert np.array_equal(car.slowing_down(v, 1.0), trial.slowing_down(v, 1.0))
    weaker = changed(trial, ["brake_share=0.7"])
    assert (weaker.slowing_down(v, 1.0) < trial.slowing_down(v, 1.0)).all()


@pytest.mark.parametrize("setting", ["wings=2", "power=-5", "power=nan", "power=inf", "power", "gear_m_per_rev=1"])
def test_wrong_settings_are_refused(setting):
    with pytest.raises(ValueError):
        changed(TrialCar(), [setting])


@pytest.mark.parametrize("values", [{}, PROPOSED])
def test_standing_figures_are_in_the_published_range(values):
    """The ranges of tests/test_dynamic_car.py."""
    found = standing_figures(TrialCar(**values))
    assert 2.0 < found["0-100 km/h s"] < 3.1 and 4.0 < found["0-200 km/h s"] < 5.8
    assert 60 < found["300-0 km/h m"] < 130
