"""Off is off: without the features of race/realism.py the drivers are the ones of race control, to the last bit."""
import numpy as np
import pytest

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import ObedientDrivers, RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.realism import NOTHING, RACE_DAY, Realism
from f1sim.race.race import Race


def test_everything_is_off_unless_the_corrected_car_races():
    assert Race("Spielberg", cars=2).realism == NOTHING
    assert full_race("Spielberg", 2, 2, "f1-2025").realism == NOTHING
    assert full_race("Spielberg", 2, 2).realism == RACE_DAY and not RACE_DAY.team_orders


def test_with_everything_off_the_drivers_are_bit_identical():
    races = [Race("Spielberg", cars=6, laps=3, seed=1) for _ in range(2)]
    controls = [RaceControl(race) for race in races]
    drivers = [kind(race, control) for kind, race, control in zip((ObedientDrivers, RacingDrivers), races, controls)]
    for _ in range(20 * 60):
        for race, control, driver in zip(races, controls, drivers):
            race.step(driver.act())
            control.update()
    for name in ("x", "y", "v", "vy", "heading", "yaw_rate", "travelled"):
        assert np.array_equal(*(getattr(race.sim, name) for race in races)), name


def test_a_feature_is_on_or_off():
    with pytest.raises(ValueError):
        Realism(starts=2)
