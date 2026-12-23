"""Fixes to the corrected car after the training round of 2026-12-21: fuel load, dirty air on each axle, the MGU-H in the log.
"f1" and "f1-2025" keep everything as it was."""
import numpy as np
import pytest

from f1sim.car.condition import Condition, ConditionParams
from f1sim.race.full_race import CORRECTED_FUEL_PER_KM, FUEL_PER_KM, full_race, openings_for, race_fuel
from f1sim.race.wake import FRONT_SHIFT, axles
from f1sim.sim.cooling import Cooling
from f1sim.sim.discs import Discs


def test_the_corrected_car_starts_with_what_it_burns_and_the_trained_cars_keep_their_fuel():
    # Arrange: the same race for both cars
    laps = 20
    # Act
    corrected, trained = race_fuel("Spielberg", laps), race_fuel("Spielberg", laps, "f1-2025")
    # Assert: 2 kg spare on top of each car's rate
    assert (corrected - 2) / (trained - 2) == pytest.approx(CORRECTED_FUEL_PER_KM / FUEL_PER_KM)
    assert CORRECTED_FUEL_PER_KM < FUEL_PER_KM


def test_dirty_air_takes_more_from_the_front_and_the_same_from_the_whole_car():
    # Arrange
    down, share = np.array([1.0, 0.8, 0.65]), 0.44
    # Act
    front, rear = axles(down, share)
    # Assert
    np.testing.assert_allclose(share * front + (1 - share) * rear, down)
    assert front[0] == rear[0] == 1.0
    assert np.all(front[1:] < down[1:]) and np.all(rear[1:] > down[1:])
    balance = share * front[2] / down[2]
    assert balance / share == pytest.approx(1 - FRONT_SHIFT * 0.35)  # 10% less front share at 10 m behind a 2025 car


def test_without_a_shift_both_axles_lose_alike():
    front, rear = axles(np.array([0.7]), 0.44, shift=0.0)
    np.testing.assert_allclose(front, rear)


@pytest.mark.parametrize("bad", [(0.0, 0.29), (1.0, 0.29), (0.44, 1.0), (0.44, -0.1)])
def test_axles_refuse_impossible_shares(bad):
    with pytest.raises(ValueError):
        axles(np.array([0.8]), *bad)


def test_the_turbine_power_that_goes_straight_to_the_motor_is_logged():
    # Arrange: a car whose MGU-H may feed the motor, at full throttle and full deployment
    cond, dt = Condition(1, ConditionParams(mguh_direct=1.0)), 0.05
    p = cond.car_params[0]
    # Act
    before = cond.state.charge[0]
    out = cond.step(dt, 70.0, 1e4, 1e4, 0.0, 0.0, 1.0, 1.0)
    # Assert: what the store lost is the motor's electricity less all that the turbine gave, both parts logged
    assert out.mguh_direct_power[0] > 0
    turbine = out.mguh_power[0] + out.mguh_direct_power[0]
    assert (cond.state.charge[0] - before) / dt == pytest.approx(turbine - out.ers_power[0] / p.mguk_efficiency, abs=1.0)


def test_without_direct_feed_nothing_goes_past_the_store():
    cond = Condition(1, ConditionParams(mguh_direct=0.0))
    out = cond.step(0.05, 70.0, 1e4, 1e4, 0.0, 0.0, 1.0, 1.0)
    assert out.mguh_direct_power[0] == 0.0


def test_only_the_corrected_car_races_in_wakes_that_the_wind_moves_and_air_that_thins():
    corrected, trained = full_race("MexicoCity", 2, 3), full_race("MexicoCity", 2, 3, "f1-2025")
    assert corrected.wake_wind is not None and trained.wake_wind is None
    corrected.sim.v[:], corrected.wake_wind.crosswind[:] = [80.0, 0.0], 4.0
    np.testing.assert_allclose(corrected._wake_drift(), [0.05, 0.2])
    assert [e.params.thin_air for e in corrected.sim.effects if isinstance(e, (Cooling, Discs))] == [True, True]
    assert [e.params.thin_air for e in trained.sim.effects if isinstance(e, Cooling)] == [False]


def test_teams_open_the_bodywork_as_far_as_the_thin_air_asks_and_no_farther_than_it_goes():
    assert openings_for(1.05, 0.15) == 0.0 and openings_for(1.0, 0.15) == 0.0
    assert openings_for(1 / 1.06, 0.15) == pytest.approx(0.4)
    assert openings_for(0.80, 0.15) == 1.0
    mexico = next(e for e in full_race("MexicoCity", 2, 3).sim.effects if isinstance(e, Cooling))
    assert (mexico.opening == 1.0).all()
