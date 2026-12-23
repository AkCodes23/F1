"""A slow car and one that arrives 40 m/s faster: the first stays where it is, the second sees where the first is going."""
import numpy as np
import pytest

from f1sim.race.closing import CROSS_S, FLAT_MPS, PIT_M
from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.paths import LEFT, LINE, RIGHT
from f1sim.race.realism import Realism
from f1sim.sim.pressure import Pressures

SLOW, QUICK = 1, 0


@pytest.fixture(scope="module")
def pair():
    race = full_race("Spielberg", 2, 12, realism=Realism(blue_flags=True))
    return race, RacingDrivers(race, RaceControl(race), pace=np.array([0.98, 0.94]), fast=True)


def put(pair, back, quick=80.0, slow=10.0, at=2047.0):
    """The slow car on the right at s = 2047 m before a braking point, where the line is on the left (seed 2 of tools/lapping_study.py)."""
    race, drivers = pair
    lap = race.sim.tracks[0].length
    race.place(QUICK, 3 * lap + at - back, float(drivers.paths.lateral(LINE, at - back)), quick)
    race.place(SLOW, 2 * lap + at, float(drivers.paths.lateral(RIGHT, at)), slow)
    drivers.expert.path[:] = LINE, RIGHT
    race.pits.calls[:] = -1
    return drivers, drivers._closing, np.array([[0.0, back], [-back, 0.0]])


def test_a_slow_car_does_not_cross_in_front_of_one_that_is_almost_there(pair):
    drivers, closing, ahead = put(pair, back=120.0)
    assert closing.arrives_in(SLOW, QUICK, 120.0) < CROSS_S
    assert closing.stays(SLOW, np.array([QUICK]), ahead[SLOW], LINE)
    assert not closing.stays(SLOW, np.array([QUICK]), ahead[SLOW], RIGHT)


def test_it_does_when_there_is_time_or_the_other_is_hardly_faster(pair):
    for change in (dict(back=245.0), dict(back=30.0, quick=16.0)):
        _, closing, ahead = put(pair, **change)
        assert not closing.stays(SLOW, np.array([QUICK]), ahead[SLOW], LINE)


def test_a_car_at_the_pit_entry_crosses_all_the_same(pair):
    race = pair[0]
    entry = race.pits.lane.entry_s
    _, closing, ahead = put(pair, back=120.0, at=(entry - PIT_M + 50.0) % race.pits._lap)
    race.pits.calls[SLOW] = 0
    assert not closing.stays(SLOW, np.array([QUICK]), ahead[SLOW], LINE)


def test_the_quick_driver_brakes_for_a_car_that_is_coming_back_to_the_line(pair):
    race, drivers = pair
    _, closing, ahead = put(pair, back=100.0)
    drivers.expert.path[SLOW] = LINE               # still beside it
    assert abs(race.sim.lateral[SLOW] - drivers.paths.lateral(LINE, race.sim.s[SLOW])) > 2.3
    assert closing.meets(QUICK, SLOW, 90.0)
    drivers._stranded = race.stranded
    assert drivers._follow(QUICK, np.array([SLOW]), ahead[QUICK]) < -10
    assert not closing.meets(SLOW, QUICK, 90.0)


def test_only_a_car_that_creeps_on_a_flat_tyre_keeps_off_the_line_all_the_way(pair):
    race, drivers = pair
    from f1sim.sim.pressure import Pressures

    _, closing, _ = put(pair, back=200.0)
    assert not closing.creeps(SLOW)
    next(e for e in race.sim.effects if isinstance(e, Pressures)).puncture(SLOW, 0)
    assert closing.creeps(SLOW)
    race.sim.v[SLOW] = 90.0
    assert not closing.creeps(SLOW)


def test_the_first_car_keeps_making_way_through_a_corner_while_another_arrives(pair):
    drivers, closing, ahead = put(pair, back=60.0, quick=70.0, slow=35.0)
    way = drivers.way
    way.wanted[SLOW], way.whom[SLOW], way.side[SLOW] = True, QUICK, RIGHT
    at = next(s for s in np.arange(2047.0, 2400.0, 2.0) if drivers._corners.ahead_of(s)[0] == 0)
    drivers.race.sim.s[SLOW] = at
    assert way.path(SLOW, np.array([QUICK]), ahead[SLOW], LINE) == RIGHT
    drivers.race.sim.v[QUICK] = 40.0
    assert way.path(SLOW, np.array([QUICK]), ahead[SLOW], LINE) == LINE


def test_a_driver_on_a_flat_tyre_does_not_go_faster_than_it_can_be_held(pair):
    """Monza, tools/lapping_study.py seed 37: at full throttle on a flat rear tyre one spun at 59 m/s in Curva Grande and was hit."""
    race, drivers = pair
    _, closing, _ = put(pair, back=240.0, slow=FLAT_MPS + 10)
    assert closing.nurses(SLOW) == np.inf
    pressures = next(e for e in race.sim.effects if isinstance(e, Pressures))
    pressures.puncture(SLOW, 3)
    assert closing.nurses(SLOW) < -5 and closing.nurses(QUICK) == np.inf
    race.sim.v[SLOW] = FLAT_MPS - 10
    assert closing.nurses(SLOW) > 5
