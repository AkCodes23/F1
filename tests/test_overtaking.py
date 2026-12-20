"""Following, attacking and defending: race/overtaking.py and its use in race/drivers.py."""
import numpy as np
import pytest

from f1sim.race.control import ObedientDrivers, RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.overtaking import FOLLOW_M, Trail, attack, follow, threatened

CAR_M = 5.5


def trail_of(speed, seconds=10.0, dt=0.05):
    """Car 0 at a steady speed from the line; car 1 stands far away."""
    trail, n = Trail(2, 2000.0), int(seconds / dt)
    for k in range(n):
        trail.update(k * dt, np.array([speed * k * dt, 1500.0]), np.array([speed, 0.0]), np.zeros(2))
    return trail, (n - 1) * dt


def test_the_trail_tells_when_a_car_was_somewhere():
    trail, _ = trail_of(50.0)
    then, speed, _ = trail.at(0, 300.0)
    assert then == pytest.approx(6.0, abs=0.1) and speed == 50


def test_a_place_where_the_leader_was_not_sets_no_limit():
    trail, now = trail_of(50.0)
    assert follow(trail, now, 0, 900.0, 50.0, CAR_M) is None


def test_a_follower_closes_a_long_gap_and_opens_a_short_one():
    trail, now = trail_of(50.0)
    place = lambda seconds: 50.0 * (now - seconds) - CAR_M - FOLLOW_M
    assert follow(trail, now, 0, place(0.6), 50.0, CAR_M) > 0
    assert follow(trail, now, 0, place(0.05), 50.0, CAR_M) < 0


def test_a_follower_brakes_where_the_leader_braked_and_not_when():
    """The leader has slowed down for a corner; the one behind is still on the straight before it."""
    trail = Trail(1, 2000.0)
    speeds = np.concatenate([np.full(100, 80.0), np.linspace(80, 30, 25)])
    s = np.cumsum(speeds) * 0.05
    for k, v in enumerate(speeds):
        trail.update(k * 0.05, s[k: k + 1], np.array([v]), np.zeros(1))
    assert follow(trail, 124 * 0.05, 0, 340.0, 80.0, CAR_M) > 0


def test_an_attack_needs_to_get_alongside_before_the_corner():
    assert attack(25.0, 85.0, 5.0, 300.0, CAR_M, False)
    assert not attack(40.0, 85.0, 0.0, 300.0, CAR_M, False)
    assert not attack(25.0, 85.0, 0.5, 60.0, CAR_M, False)


def test_a_driver_may_not_move_over_once_the_braking_has_begun():
    assert threatened(20.0, 80.0, 5.0, 200.0)
    assert not threatened(20.0, 80.0, 5.0, 40.0)   # too late: that would be moving under braking
    assert not threatened(20.0, 80.0, -2.0, 200.0)  # nobody is attacking


def test_a_faster_car_gets_past_a_slower_one_without_contact():
    race = full_race("Spielberg", 2, 3)
    race.pits.own_call[:] = True  # nobody stops for tyres
    control = RaceControl(race)
    drivers = ObedientDrivers(race, control, pace=np.array([0.94, 0.985]), fast=True)
    while not race.finished and race.t < 300:
        race.step(drivers.act())
        control.update()
    assert race.distance[1] > race.distance[0]
    assert race.hits.sum() == 0 and not race.out.any() and not control.warnings.any()


def test_nobody_lifts_off_on_the_way_to_the_first_corner():
    race = full_race("Spielberg", 8, 3)
    drivers = ObedientDrivers(race, RaceControl(race), fast=True)
    before = race.sim.v.copy()
    while race.t < 3.5:
        race.step(drivers.act())
        assert (race.sim.v > before - 0.5).all(), (race.t, race.sim.v)
        before = np.maximum(before, race.sim.v)


def test_a_driver_who_brakes_later_pulls_out_shortly_before_the_corner_and_not_earlier():
    """28 m behind at the same speed: 15 m of later braking bring it alongside, the slipstream is kept until then."""
    assert attack(28.0, 85.0, 0.5, 170.0, CAR_M, False, later=15.0)
    assert not attack(28.0, 85.0, 0.5, 170.0, CAR_M, False)
    assert not attack(28.0, 85.0, 0.5, 400.0, CAR_M, False, later=15.0)


def test_speed_from_the_slipstream_is_not_counted_on_for_a_whole_straight():
    assert not attack(40.0, 85.0, 3.0, 680.0, CAR_M, True)  # 8 s before the corner
    assert attack(40.0, 85.0, 3.0, 680.0, CAR_M, True, lasts_s=np.inf)  # with the flap open it goes on
