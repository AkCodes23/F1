"""Off is off: without the features of race/realism.py the drivers are the ones of race control, to the last bit."""
import numpy as np
import pytest

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import ObedientDrivers, RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.realism import NOTHING, RACE_DAY, Realism
from f1sim.race.race import Race
from f1sim.sim.cooling import Cooling
from f1sim.sim.damage import Damage
from f1sim.sim.discs import Discs
from f1sim.sim.fuel_tank import FuelTank
from f1sim.sim.wheels import Wheels


def test_everything_is_off_unless_the_corrected_car_races():
    assert Race("Spielberg", cars=2).realism == NOTHING
    assert full_race("Spielberg", 2, 2, "f1-2025").realism == NOTHING
    assert full_race("Spielberg", 2, 2).realism == RACE_DAY and not RACE_DAY.team_orders


def test_races_of_the_corrected_car_have_the_effects_that_a_bare_simulator_leaves_out():
    def of(kind, race):
        return next((e for e in race.sim.effects if isinstance(e, kind)), None)
    race, older = full_race("Spielberg", 2, 2), full_race("Spielberg", 2, 2, "f1-2025")
    assert of(FuelTank, race) and of(Damage, race).params.sided and of(Discs, race).params.dirty_air > 0
    assert of(Cooling, race).params.dirty_air_temp > 0 and of(Wheels, race).params.split_yaw and not of(Wheels, race).params.body_roll
    assert not of(FuelTank, older) and not of(Damage, older).params.sided and not of(Wheels, older).params.split_yaw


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
