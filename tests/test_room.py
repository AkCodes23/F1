"""Which path a driver of the corrected car can still reach, and whom it sees on another one (race/room.py, race/path_choice.py)."""
import numpy as np
import pytest

from f1sim.race.drivers import RaceDrivers
from f1sim.race.full_race import full_race
from f1sim.race.paths import LEFT, LINE
from f1sim.race.room import within_reach


@pytest.fixture(scope="module")
def monza():
    race = full_race("Monza", 2, 3)
    drivers = RaceDrivers(race, pace=np.array([0.98, 0.98]), fast=True)
    drivers._stranded = np.zeros(2, dtype=bool)
    return race, drivers


def put(pair, car, s, path, speed):
    race, drivers = pair
    race.place(car, race.sim.tracks[0].length + s, float(drivers.paths.lateral(path, s)), speed)
    drivers.expert.path[car] = path


def test_nobody_changes_to_a_line_that_turns_to_the_side_where_the_car_is(monza):
    """16 cars, 8 laps, seed 3: one 5 m left of the line went for it at the moment it turned left into Ascari, and was led onto the grass."""
    race, drivers = monza
    put(monza, 1, 1000.0, LINE, 40.0)
    put(monza, 0, 3902.0, LEFT, 45.5)
    assert within_reach(drivers, 0, LINE, np.array([], dtype=int)) == LEFT
    put(monza, 0, 4600.0, LEFT, 80.0)              # on the straight after it there is all the room
    assert within_reach(drivers, 0, LINE, np.array([], dtype=int)) == LINE


def test_a_driver_in_a_bend_sees_that_the_path_beside_comes_into_its_own(monza):
    """The way out of Ascari is flat out on the line, and a corner to brake for on the path beside it (seed 3, 10 laps)."""
    race, drivers = monza
    put(monza, 0, 4072.0, LINE, 54.0)
    put(monza, 1, 4086.0, LEFT, 50.0)
    assert drivers._corners.ahead_of(4072.0)[0] > 200
    assert drivers._meet(0, 1)
