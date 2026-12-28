"""The stint model behind tools/check_tyres.py, on made-up laps: no racing line has to be worked out."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.car.compounds import for_circuit
from f1sim.car.condition import HARD, MEDIUM, SOFT, ConditionParams
from f1sim.car.params import CARS
from f1sim.car.dynamic import GRAVITY
from f1sim.sim.tyre_laps import GRIPS, RaceLap, _friction, peak_slip, race_lap, scaled_grip, slip_at, stint

CAR = CARS["f1-2025"]


def lap_of(front, rear, seconds=80.0):
    n = round(seconds / 0.05)
    return RaceLap(np.full(n, 60.0), np.full(n, front), np.full(n, rear), np.ones(n), 110 - 30 * GRIPS)


def test_scaled_grip_scales_every_force_of_the_tyre():
    less = scaled_grip(CAR, 0.9)
    for load in (3000.0, 12000.0):
        for lateral in (0.0, 40.0):
            assert less.axle_grip(less.mu_front, load, lateral) == pytest.approx(0.9 * CAR.axle_grip(CAR.mu_front, load, lateral))


def test_peak_slip_angle_lies_between_the_published_ones():
    assert 8.0 < np.degrees(peak_slip(CAR)) < 9.0  # Perantoni and Limebeer 2014: 9 degrees at 2 kN, 8 at 6 kN


def test_slip_grows_with_the_share_of_grip_in_use():
    assert slip_at(CAR, 0.0) == 0
    assert np.all(np.diff(slip_at(CAR, np.linspace(0, 1, 20))) > 0)


def test_softer_tyres_start_faster_and_fade_sooner():
    lap = lap_of(18e3, 35e3)
    run = stint(lap, for_circuit("Budapest"), 30)
    seconds = lap.seconds(run.grip)
    assert seconds[2, SOFT] < seconds[2, MEDIUM] < seconds[2, HARD]
    faded = seconds[-1] - seconds[4]
    assert faded[SOFT] > faded[MEDIUM] > faded[HARD] > 0


def test_a_tyre_without_grip_is_worked_less():
    lap = lap_of(18e3, 35e3)
    p = for_circuit("Budapest")
    strong, weak = (stint(lap, replace(p, compound_grip=(g,) * 5), 5).wear[-1, MEDIUM] for g in (1.0, 0.8))
    assert weak < strong


def test_2025_tyres_grain_on_a_freezing_lap_and_not_on_a_warm_one():
    cold, warm = (stint(lap_of(front, 2 * front), for_circuit("Baku"), 8).grain[-1, MEDIUM] for front in (4e3, 18e3))
    assert warm < 0.01 and cold > 10 * warm and cold > 0.1


def test_new_losses_are_off_without_the_2025_tyres():
    run = stint(lap_of(18e3, 35e3), ConditionParams(), 3)
    assert not run.aged.any() and not run.grain.any()


@pytest.mark.parametrize("effort", [0.0, 1.01, np.nan])
def test_impossible_effort_is_refused(effort):
    with pytest.raises(ValueError, match="effort"):
        race_lap("Monza", CAR, effort)


def test_a_banked_road_carries_part_of_the_car():
    """At one speed the tyres have less to do in a bend that is banked inwards and more in one that falls outwards."""
    v, along = np.full(3, 60.0), np.zeros(3)
    lean, curvature = np.sin(np.radians([0.0, -15.0, 5.0])), 1 / 150  # a left-hand bend: - is banked inwards
    front, rear, used = _friction(CAR, v, np.abs(curvature * v**2 + GRAVITY * lean), along, -curvature * v**2 * lean)
    assert front[1] < front[0] < front[2] and rear[1] < rear[0] < rear[2] and used[1] < used[0] < used[2]


def lost(lap, params, laps=25):
    seconds = lap.seconds(stint(lap, params, laps).grip)[:, MEDIUM]
    return seconds[-1] - seconds[4]


def test_a_cold_night_does_not_keep_the_tyres_new():
    """Sakhir lost most of all circuits on the second coldest road."""
    lap, p = lap_of(14e3, 34e3), for_circuit("Sakhir")
    cold, mild = (lost(lap, replace(p, air_temp=air, road_temp=road)) for air, road in ((18, 24), (25, 40)))
    assert cold > 0.6 * mild


def test_a_hard_road_costs_more_than_a_smooth_one_for_the_same_work():
    lap = lap_of(14e3, 34e3)
    assert lost(lap, for_circuit("Sakhir")) > 2 * lost(lap, for_circuit("Monza"))
