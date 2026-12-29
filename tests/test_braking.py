import numpy as np

from f1sim.race.drivers import RaceDrivers
from f1sim.race.race import Race
from f1sim.sim.dynamics import COND

CAR = "f1-2025-calibrated"
TURN_3_M = 1275.0          # m: about where the braking zone of Spielberg's hairpin at the top of the hill starts


def two_cars(before_braking: float, gap: float, speeds: tuple[float, float]):
    """Car 0 `before_braking` m ahead of the braking point of Turn 3, car 1 `gap` m behind it."""
    race = Race("Spielberg", cars=2, laps=1, car=CAR)
    drivers = RaceDrivers(race)
    braking = min(drivers._corners.starts, key=lambda s: abs(s - TURN_3_M))
    race.place(0, distance=braking - before_braking, speed=speeds[0])
    race.place(1, distance=braking - before_braking - gap, speed=speeds[1])
    return race, drivers, gap - race.sim.car.length - 2.0


def test_a_much_faster_car_close_behind_before_a_hairpin_has_to_brake():
    race, drivers, gap = two_cars(before_braking=30.0, gap=10.0, speeds=(70.0, 88.0))
    most = drivers._room.most(1, 0, gap, felt=np.ones(2))
    assert most < 0


def test_far_from_a_corner_nothing_is_taken_away():
    race, drivers, gap = two_cars(before_braking=600.0, gap=15.0, speeds=(80.0, 84.0))
    most = drivers._room.most(1, 0, gap, felt=np.ones(2))
    assert most == np.inf


def test_downforce_lost_in_the_air_of_the_car_ahead_means_braking_earlier():
    race, drivers, gap = two_cars(before_braking=60.0, gap=12.0, speeds=(75.0, 88.0))
    clean = drivers._room.most(1, 0, gap, felt=np.ones(2))
    race.sim.cond[1, COND["lift_front"]] = race.sim.cond[1, COND["lift_rear"]] = 0.6
    in_wake = drivers._room.most(1, 0, gap, felt=np.ones(2))
    assert clean == np.inf and in_wake < 0


def test_drivers_of_the_car_that_trained_drivers_belong_to_are_unchanged():
    race = Race("Spielberg", cars=2, laps=1, car="f1-2025")
    drivers = RaceDrivers(race)
    assert drivers._room is None


def test_a_car_that_drives_on_after_the_corner_is_followed_closer_into_the_braking_zone():
    """Up to 0.2.23 a driver 60 m behind braked as if the car ahead would stop at the corner, and never got near enough to pass."""
    race, drivers, gap = two_cars(before_braking=20.0, gap=30.0, speeds=(78.0, 88.0))
    waits = drivers._room.most(1, 0, gap, felt=np.ones(2), drives_on=0.0)
    follows = drivers._room.most(1, 0, gap, felt=np.ones(2), drives_on=0.6)
    assert waits < 0 and follows > waits
