"""What drivers of the corrected car do close to another one, and when their own tyres give up."""
import numpy as np
import pytest

from f1sim.race.closing import FLAT_BRAKES
from f1sim.race.drivers import RaceDrivers
from f1sim.race.full_race import full_race
from f1sim.race.paths import LEFT, LINE
from f1sim.sim.dynamics import FORCE

HAIRPIN_M = 3505.0         # Miami: the slowest corner, with 10 m of road on its inside


@pytest.fixture(scope="module")
def miami():
    race = full_race("Miami", 2, 3)
    return race, RaceDrivers(race, pace=np.array([0.98, 0.98]), fast=True)


def put(pair, car, s, beside, speed, path=LINE):
    race, drivers = pair
    race.place(car, race.sim.tracks[0].length + s, float(drivers.paths.lateral(path, s)) + beside, speed)
    drivers.expert.path[car] = path


def test_two_cars_nose_to_tail_in_a_hairpin_are_as_near_as_they_look(miami):
    race, drivers = miami
    sim = race.sim
    put(miami, 0, HAIRPIN_M + 9.0, 0.0, 14.0); put(miami, 1, HAIRPIN_M, 0.0, 14.0)
    front, beside = drivers._seen()
    apart = np.hypot(sim.x[0] - sim.x[1], sim.y[0] - sim.y[1])
    assert front[1, 0] > 0 > front[0, 1]
    assert np.hypot(front[1, 0], beside[1, 0]) == pytest.approx(apart)
    assert abs(apart - 9.0) > 0.5                  # the metres along the middle of the road are something else


def test_a_car_whose_front_tyres_slide_wide_lifts_and_one_on_its_path_does_not(miami):
    race, drivers = miami
    bend = drivers.expert._bend[LINE][:drivers.expert._n[LINE]]
    k = int(np.abs(bend).argmax())
    s = float(drivers.expert.stations[LINE][k])
    put(miami, 0, s, -2.0 * np.sign(bend[k]), 15.0); put(miami, 1, s - 200.0, 0.0, 15.0)
    race.sim.force[:, FORCE["slip_front"]] = 0.14
    wide = drivers._washed_wide()
    assert -8.0 <= wide[0] < -2.0 and wide[1] == np.inf
    race.sim.force[:, FORCE["slip_front"]] = 0.05    # wide, but the tyres can still turn it in
    assert drivers._washed_wide()[0] == np.inf


def test_a_flat_tyre_at_full_speed_is_no_reason_to_brake_with_all_there_is(miami):
    race, drivers = miami
    put(miami, 0, 1000.0, 0.0, 88.0)
    race.trouble._pressures.puncture(0, 3)
    try:
        most = drivers._closing.nurses(0)
        rolls = race.sim.car.drag_force(88.0) / race.sim.car.mass
        assert most == pytest.approx(-rolls - FLAT_BRAKES)
    finally:
        race.trouble._pressures.renew(race.sim, 0)
