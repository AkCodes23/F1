"""Every circuit's asphalt has a grip of its own, and only the corrected car feels it."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from f1sim.car.asphalt import GRIP, on_asphalt
from f1sim.car.params import CARS
from f1sim.car.race_car import CORRECTED, NEXT, race_car
from f1sim.track import catalog_v2


def test_every_circuit_has_a_grip_near_that_of_the_others():
    assert set(GRIP) == set(catalog_v2.CIRCUITS)
    values = np.array(list(GRIP.values()))
    assert abs(values.mean() - 1.0) < 0.01  # the average grip belongs to the car
    assert 0.9 < values.min() and values.max() < 1.12


@pytest.mark.parametrize("load", [2000.0, 5000.0, 9000.0])
def test_every_load_gains_alike(load):
    car = CARS[CORRECTED]
    better = on_asphalt(car, 1.05)
    assert better.axle_grip(better.mu_front, load, 20.0) == pytest.approx(1.05 * car.axle_grip(car.mu_front, load, 20.0))


def test_the_car_that_races_there_has_it():
    slippery, grippy = race_car(CORRECTED, "Miami"), race_car(CORRECTED, "Shanghai")
    assert slippery.mu_rear / CARS[CORRECTED].mu_rear == pytest.approx(GRIP["Miami"])
    assert grippy.mu_front / slippery.mu_front == pytest.approx(GRIP["Shanghai"] / GRIP["Miami"])


@pytest.mark.parametrize("name", [n for n in CARS if n not in (CORRECTED, NEXT)])
def test_other_cars_stay_as_they_are(name):
    assert race_car(name, "Miami") is CARS[name]


def test_the_fit_gives_few_corners_less_say():
    path = Path(__file__).resolve().parents[1] / "tools/fit_asphalt.py"
    spec = importlib.util.spec_from_file_location("fit_asphalt", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    speeds = lambda corners: np.repeat(50 * np.log(tool.FINE)[:, None] + 9.0, corners, axis=1)  # 5% faster than the usual 4%
    few, many = (tool.FINE[tool.best_grip(speeds(n), 4.0)] for n in (2, 200))
    assert many == pytest.approx(np.exp(-0.1), abs=0.01)
    assert many < few < 1.0
