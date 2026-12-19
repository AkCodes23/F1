"""Changing from one path to another without losing the car (race/easing.py)."""
import numpy as np
import pytest

from f1sim.race.drivers import RaceDrivers
from f1sim.race.easing import Easing, change_path
from f1sim.race.paths import LEFT, LINE, RIGHT
from f1sim.race.race import Race
from f1sim.sim.weather import Sky, Weather


def swerve(rain, at_m, old, new, at_once=False):
    """Largest slide (deg) and the way off the new path 4 s later, of a car that changes path on a straight."""
    race = Race("Spielberg", cars=1, laps=2, wearing=True, fuel=12.0, effects=[Sky(Weather(rain=rain, water=0.05 * (rain > 0)))])
    race.sim.condition.reset(0, fuel=12.0, compound=3 if rain else 1)
    drivers = RaceDrivers(race, pace=np.array([0.97]))
    drivers._wanted = lambda c, others, ahead: new if at_m < race.sim.s[c] < 4000 else old
    if at_once:
        drivers._easing.start = lambda *change: None  # neither the smooth way over nor the gentler throttle
    slide, since = 0.0, None
    while race.t < 60 and (since is None or race.t - since < 4) and not race.out[0]:
        race.step(drivers.act())
        since = race.t if since is None and drivers.expert.path[0] == new and at_m < race.sim.s[0] < 4000 else since
        if since is not None:
            slide = max(slide, abs(np.degrees(np.arctan2(race.sim.vy[0], race.sim.v[0]))))
    assert since is not None and not race.out[0]
    return slide, abs(drivers.expert.offset[0])


PLACES = [(680.0, LEFT, LINE), (680.0, LINE, LEFT), (1640.0, LINE, RIGHT)]  # full power, and the new path is far away


@pytest.mark.parametrize("at_m, old, new", PLACES)
def test_a_driver_under_power_moves_over_without_sliding_in_the_rain(at_m, old, new):
    slide, off_path = swerve(10.0, at_m, old, new)
    assert slide < 2 and off_path < 1.0


def test_aiming_at_the_new_path_at_once_is_what_makes_it_slide():
    assert swerve(10.0, *PLACES[0], at_once=True)[0] > 3


def test_the_way_over_starts_as_the_car_moves_and_ends_on_the_new_path():
    start, end = change_path(3.0, -1.0, 2.0, 0.0), change_path(3.0, -1.0, 2.0, 2.0)
    np.testing.assert_allclose(start, [3.0, -1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(end, [0.0, 0.0, 0.0], atol=1e-12)


def test_less_grip_means_a_longer_way_over():
    easing = Easing(2)
    easing.start(np.array([True, True]), np.array([3.0, 3.0]), np.zeros(2), np.array([45.0, 25.0]))
    assert easing.lasts[1] > easing.lasts[0]
