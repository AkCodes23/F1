"""Fuel moves the centre of mass and slows the turn-in (sim/fuel_tank.py)."""
import numpy as np
import pytest

from f1sim.car.race_car import CORRECTED, race_car
from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import FORCE
from f1sim.sim.fuel_tank import FuelTank, FuelTankParams, centre
from f1sim.sim.ride import Ride

CAR = race_car(CORRECTED, "Monza")
FRONT, REAR = FORCE["load_front"], FORCE["load_rear"]


def driven(fuel, *effects, steps=40, speed=60.0, steer=0.0):
    """A car on a flat road that holds its speed for two seconds."""
    sim = BatchSim(["Monza"], 1, CAR, plain=True, wearing=True, effects=effects)
    sim.free_drive = True
    sim.fit(0, fuel=fuel, tyre_temp=95)
    sim.place(0, 0.0, speed=speed)
    for _ in range(steps):
        sim.step(np.array([[steer, np.clip(0.5 + speed - sim.v[0], -1, 1)]]))
    return sim


def test_a_full_tank_moves_the_weight_back_and_adds_inertia():
    behind, above, inertia = centre(110.0, 798.0, 0.30, FuelTankParams())
    assert behind == pytest.approx(110 / 908 * 0.20)
    assert abs(above) < 0.005 and 5 < inertia < 20
    half = centre(40.0, 798.0, 0.30, FuelTankParams())
    assert half[1] < 0  # what is left in the tank lies low


def test_the_axles_carry_the_moved_weight():
    without, with_tank = driven(110.0), driven(110.0, FuelTank())
    moved = with_tank.force[0, REAR] - without.force[0, REAR]
    tank = with_tank.effects[0]
    assert moved == pytest.approx(with_tank.mass[0] * 9.81 * tank.behind[0] / CAR.wheelbase, rel=0.05)
    total = lambda sim: sim.force[0, FRONT] + sim.force[0, REAR]
    assert total(with_tank) == pytest.approx(total(without), rel=2e-3)


def test_with_the_fuel_of_the_fitted_car_nothing_changes():
    fitted = CAR.mass - 798.0
    a, b = driven(fitted, steps=1, steer=0.3), driven(fitted, FuelTank(), steps=1, steer=0.3)
    np.testing.assert_allclose(a.force, b.force, rtol=1e-6, atol=1e-6)


def test_a_steady_bend_stays_balanced():
    """The weight goes back and the rear tyres carry more of the bend: with grip in proportion to load the angle hardly moves."""
    a, b = driven(110.0, Ride(), steps=60, steer=0.4), driven(110.0, FuelTank(), Ride(), steps=60, steer=0.4)
    assert b.yaw_rate[0] == pytest.approx(a.yaw_rate[0], rel=0.03)
    assert b.vy[0] == pytest.approx(a.vy[0], abs=0.35)   # 0.3 deg of rear slip; with the friction of before 2026-12-23 it was 0.2


def test_a_full_car_turns_in_more_slowly_with_the_tank():
    a, b = driven(110.0, steps=0), driven(110.0, FuelTank(FuelTankParams(behind=0.0)), steps=0)
    for sim in (a, b):
        for _ in range(4):
            sim.step(np.array([[0.5, 0.0]]))
    assert 0.95 * a.yaw_rate[0] < b.yaw_rate[0] < a.yaw_rate[0]


def test_it_needs_a_tank_and_believable_numbers():
    with pytest.raises(ValueError):
        BatchSim(["Monza"], 1, CAR, effects=[FuelTank()])
    for bad in (dict(area=0.0), dict(behind=float("nan")), dict(length=5.0)):
        with pytest.raises(ValueError):
            FuelTankParams(**bad)
