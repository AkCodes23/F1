"""tools/measure_stints.py finds the degradation that was put into made-up races."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import measure_stints as M  # noqa: E402

LAPS, FUEL = 60, 0.055
LOSS, PACE = {"MEDIUM": 0.08, "HARD": 0.03}, {"MEDIUM": 80.0, "HARD": 80.6}


def made_up_race(seed=0, noise=0.1, safety_car=()):
    rng = np.random.default_rng(seed)
    start, laps, stints, pits = datetime(2025, 1, 1), [], [], []
    for car in range(16):
        stop, kinds = 15 + car, ("MEDIUM", "HARD") if car % 2 else ("HARD", "MEDIUM")
        at = start + timedelta(seconds=5 * car)
        pits.append(dict(driver_number=car, lap_number=stop))
        for first, last, kind in ((1, stop, kinds[0]), (stop + 1, LAPS, kinds[1])):
            stints.append(dict(driver_number=car, lap_start=first, lap_end=last, compound=kind, tyre_age_at_start=0))
            for lap in range(first, last + 1):
                t = PACE[kind] + 0.1 * car + LOSS[kind] * (lap - first) - FUEL * lap + rng.normal(0, noise)
                t += 30 * (lap in safety_car) + 20 * (lap == stop) + 5 * (lap == 1)
                laps.append(dict(driver_number=car, lap_number=lap, lap_duration=t, date_start=at.isoformat(),
                                 is_pit_out_lap=lap == stop + 1))
                at += timedelta(seconds=t)
    weather = [dict(air_temperature=25.0, track_temperature=40.0, rainfall=0)]
    return dict(laps=laps, stints=stints, pits=pits, weather=weather)


def test_finds_the_degradation_and_the_gap():
    found = M.measure(made_up_race(), FUEL)
    for kind, loss in LOSS.items():
        assert found.loss[kind].value == pytest.approx(loss, abs=0.01)
        assert found.loss[kind].low < loss < found.loss[kind].high
    worn = M.FIRST_AGE * (LOSS["MEDIUM"] - LOSS["HARD"])  # the gap holds for tyres of that age
    assert found.gap("HARD", "MEDIUM").value == pytest.approx(0.6 - worn, abs=0.05)


def test_laps_behind_a_safety_car_and_pit_laps_do_not_count():
    table = M.clean_laps(made_up_race(safety_car=(20, 21, 22)), FUEL)
    assert not np.isin(table.lap, (1, 20, 21, 22)).any()
    assert table.time.max() < 90
    found = M.measure(made_up_race(safety_car=(20, 21, 22)), FUEL)
    assert found.loss["HARD"].value == pytest.approx(0.03, abs=0.01)


def test_cars_close_behind_another_can_be_left_out():
    race = made_up_race()
    everyone, alone = M.clean_laps(race, FUEL), M.clean_laps(race, FUEL, clear_s=6.0)
    assert 0 < len(alone.lap) < len(everyone.lap)


def test_spread_of_the_methods_holds_the_truth_when_the_fuel_figure_is_wrong():
    """Fuel and age of the tyre grow together, so a wrong fuel figure goes straight into the loss."""
    race = made_up_race()
    wrong = 1.25 * FUEL
    low, high = M.spread(race, wrong)["HARD"]
    assert M.measure(race, wrong).loss["HARD"].low > LOSS["HARD"]  # sampling alone does not see the error
    assert low < LOSS["HARD"] < high


def test_the_trend_over_the_race_is_found_without_a_fuel_figure():
    loss, trend = M.free_trend(made_up_race())
    assert trend == pytest.approx(FUEL, abs=0.005)
    assert loss["MEDIUM"] == pytest.approx(LOSS["MEDIUM"], abs=0.01)
