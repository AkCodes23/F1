"""The engine of the race-condition model follows the power its car was fitted with."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim
from f1sim.sim.power_unit import PowerUnit

OLD, NEW = CARS["f1-2025"], CARS["f1-2025-calibrated"]


def engine(car, effects=()):
    return BatchSim(["Monza"], 1, car, wearing=True, effects=effects).condition.car_params[0].engine_power


def full_power(car, wearing, effects=()):
    sim = BatchSim(["Monza"], 1, car, plain=True, wearing=wearing, effects=effects)
    sim.free_drive = True
    sim.place(0, s=0.0, speed=80)
    for _ in range(20):
        sim.step(np.array([[0.0, 1.0]]))
    return sim.force[0, 10]


def test_the_old_car_keeps_exactly_the_engine_it_had():
    assert engine(OLD) == 550e3


def test_a_car_fitted_with_more_power_has_a_stronger_engine_in_races():
    assert engine(NEW) > engine(OLD) and full_power(NEW, True) > full_power(OLD, True)


def test_engine_and_motor_together_give_the_power_measured_in_real_laps():
    assert full_power(NEW, True) == pytest.approx(NEW.power, rel=0.02)  # not a sixth more: docs/CALIBRATION.md


def test_engine_modes_start_from_the_cars_own_engine():
    unit = PowerUnit()
    sim = BatchSim(["Monza"], 1, NEW, wearing=True, effects=[unit])
    before = engine(NEW)
    unit.set_mode(0, engine="save")
    assert sim.condition.car_params[0].engine_power == pytest.approx(before * unit.params.save_power)
