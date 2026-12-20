"""The rule driver lets go of the brakes when the rear slides more than the front, where a slide costs downforce."""
import numpy as np
import pytest

from f1sim.car.race_car import CORRECTED
from f1sim.race.drivers import RaceDrivers
from f1sim.race.full_race import full_race
from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import FORCE
from f1sim.sim.expert import ExpertDriver


def braking(rear_deg, front_deg=4.0, releases=True, want=-30.0):
    sim = BatchSim(["Monza"], 1, "f1-2025")
    sim.place(0, s=0.0, speed=60.0)
    sim.force[0, FORCE["slip_rear"]], sim.force[0, FORCE["slip_front"]] = np.radians([rear_deg, front_deg])
    driver = ExpertDriver(sim)
    driver.releases_brakes = releases
    return driver._pedal(np.array([60.0]), np.array([want]), np.zeros(1), np.array([15.0]))[0]


def test_it_brakes_as_usual_while_the_front_slides_as_much():
    assert braking(4.0) == braking(4.0, releases=False) < 0


def test_it_lets_go_the_more_the_rear_slides_beyond_the_front():
    usual, some, much = braking(4.0), braking(6.0), braking(10.0)
    assert usual < some < 0 and much == pytest.approx(0.0)


def test_it_also_eases_a_light_touch_of_the_brakes():
    assert braking(4.0, want=-16.0) < braking(6.0, want=-16.0) < 0


def test_the_side_of_the_slide_does_not_matter():
    assert braking(-6.0, -4.0) == braking(6.0, 4.0)


@pytest.mark.parametrize("car, releases", [(CORRECTED, True), ("f1-2025", False)])
def test_only_where_a_slide_costs_downforce(car, releases):
    assert RaceDrivers(full_race("Spielberg", 2, 2, car)).expert.releases_brakes is releases
