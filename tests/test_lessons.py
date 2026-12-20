"""Drivers who learn from the difference to their best and last lap, corner by corner: race/lessons.py."""
import numpy as np
import pytest

from f1sim.race.drivers import RaceDrivers
from f1sim.race.full_race import full_race
from f1sim.race.lessons import MOST, LEAST, Lessons

STARTS = np.array([100.0, 400.0, 800.0])  # braking points on a lap of 1000 m
LAP = 1000.0


def drive(lessons, laps, seconds, clean=lambda lap, part: True, slid=lambda lap, part: False, start=0.0):
    """One car. `seconds(part, extra, lap)`: the time that a part of the lap takes with that much more grip used."""
    t, starts = start, [*STARTS, STARTS[0] + LAP]
    for lap in range(laps):
        for part in range(len(STARTS)):
            took = seconds(part, lessons.extra[0, part], lap)
            for share in np.linspace(0, 1, 21)[:-1]:
                s = (starts[part] + share * (starts[part + 1] - starts[part])) % LAP
                lessons.update(t + share * took, np.array([s]), np.array([clean(lap, part)]), np.array([slid(lap, part)]))
            t += took
    return t


def test_a_driver_goes_faster_where_more_grip_pays():
    lessons = Lessons(1, STARTS, LAP)
    drive(lessons, 12, lambda part, extra, lap: 10.0 - 20 * extra)
    assert (lessons.extra[0] > 0.01).all() and (lessons.extra <= MOST).all()


def test_a_driver_settles_near_the_best_amount_of_each_corner():
    lessons, best = Lessons(1, STARTS, LAP), np.array([0.012, -0.008, 0.0])
    drive(lessons, 40, lambda part, extra, lap: 10.0 + 4000 * (extra - best[part])**2)
    assert lessons.extra[0] == pytest.approx(best, abs=0.006)


def test_a_part_driven_behind_another_car_teaches_nothing():
    lessons = Lessons(1, STARTS, LAP)
    drive(lessons, 5, lambda part, extra, lap: 10.0, clean=lambda lap, part: part != 1)
    assert lessons.extra[0, 1] == 0 and np.isinf(lessons.best[0, 1])


def test_worn_tyres_everywhere_are_not_taken_for_a_mistake_in_each_corner():
    lessons = Lessons(1, STARTS, LAP)
    drive(lessons, 20, lambda part, extra, lap: (10.0 - 20 * extra) * (1 + 0.004 * lap))
    assert (lessons.extra[0] > 0.0).all()


def test_a_slide_makes_a_driver_more_careful_there_only():
    lessons = Lessons(1, STARTS, LAP)
    drive(lessons, 5, lambda part, extra, lap: 10.0, slid=lambda lap, part: lap == 3 and part == 2)
    assert lessons.extra[0, 2] < min(lessons.extra[0, :2]) and lessons.extra[0, 2] >= LEAST



def test_drivers_in_a_race_learn_and_stay_on_the_road():
    race = full_race("Spielberg", 1, 12)
    drivers = RaceDrivers(race, pace=np.full(race.sim.n_cars, 0.96), fast=True)
    while not race.finished and race.t < 900:
        race.step(drivers.act())
    assert np.abs(drivers.lessons.extra[0]).max() > 0.005 and np.isfinite(drivers.lessons.best[0]).all()
    assert not race.out.any()
