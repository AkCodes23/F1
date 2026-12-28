"""Following, attacking and defending: race/overtaking.py and its use in race/drivers.py."""
import numpy as np
import pytest

from f1sim.race.control import ObedientDrivers, RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.overtaking import (AGGRESSIVE, FOLLOW_M, STANDARD, DrivingStyle, Trail, attack, follow,
                                   threatened)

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


def test_a_faster_car_gets_past_a_slower_one_mostly_without_contact():
    """About 2 s a lap faster. With 1 s a lap (0.94 here) a pass within 3 laps is not to be asked for: in real races such a car
    gets by on 11% of the laps (strategy notes in race/rejoin.py). Not at Spielberg: there this car stays behind for more than 5 laps, while
    a field of 16 makes 3.0 passes per 100 car-laps over a whole race (3.4 in the real ones). Known limit: over 32 pairs of speeds 7 touch at the
    apex of the first chicane since the asphalt has a grip of its own (2 before). None may go out, and one of these three may touch."""
    passed = touched = 0
    for slower in (0.89, 0.90, 0.91):
        race = full_race("Monza", 2, 3)
        race.pits.own_call[:] = True  # nobody stops for tyres
        control = RaceControl(race)
        drivers = ObedientDrivers(race, control, pace=np.array([slower, 0.985]), fast=True)
        while not race.finished and race.t < 400:
            race.step(drivers.act())
            control.update()
        assert not race.out.any() and not control.warnings.any()
        passed += race.distance[1] > race.distance[0]
        touched += race.hits.any()
    assert passed >= 1 and touched <= 1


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


def test_aggressive_driving_style_has_expected_constants_and_standard_matches_defaults():
    assert isinstance(STANDARD, DrivingStyle) and isinstance(AGGRESSIVE, DrivingStyle)
    assert STANDARD.follow_s == 0.18 and STANDARD.chase_s == 0.08 and STANDARD.dare == 1.03
    assert STANDARD.defends == 0.5 and STANDARD.pass_within_s == 0.8 and STANDARD.closing == 1.0
    assert STANDARD.faster == 0.015 and STANDARD.alongside_s == 0.26 and STANDARD.late_move_s == 2.2
    assert STANDARD.boost_s == 1.0 and STANDARD.boost_least == 0.15 and STANDARD.defend_s == 0.6
    assert STANDARD.threat_mps == 1.0 and STANDARD.pace_spread == 0.015
    assert AGGRESSIVE.follow_s == 0.14 and AGGRESSIVE.chase_s == 0.05 and AGGRESSIVE.dare == 1.045
    assert AGGRESSIVE.defends == 0.80 and AGGRESSIVE.pass_within_s == 1.25 and AGGRESSIVE.closing == 0.45
    assert AGGRESSIVE.faster == 0.008 and AGGRESSIVE.alongside_s == 0.34 and AGGRESSIVE.late_move_s == 2.8
    assert AGGRESSIVE.boost_s == 1.4 and AGGRESSIVE.boost_least == 0.10 and AGGRESSIVE.defend_s == 0.9
    assert AGGRESSIVE.threat_mps == 0.5 and AGGRESSIVE.pace_spread == 0.008


def test_aggressive_attack_and_threatened_trigger_earlier_than_standard():
    # 27 m ahead at 80 m/s, closing 0.5 m/s, 160 m to braking: only AGGRESSIVE pulls out.
    assert not attack(27.0, 80.0, 0.5, 160.0, CAR_M, False)
    assert not attack(27.0, 80.0, 0.5, 160.0, CAR_M, False, style=STANDARD)
    assert attack(27.0, 80.0, 0.5, 160.0, CAR_M, False, style=AGGRESSIVE)
    # 24 m behind at 80 m/s, closing 0.8 m/s, 200 m to braking: only AGGRESSIVE defends.
    assert not threatened(24.0, 80.0, 0.8, 200.0)
    assert not threatened(24.0, 80.0, 0.8, 200.0, style=STANDARD)
    assert threatened(24.0, 80.0, 0.8, 200.0, style=AGGRESSIVE)
    # 50 m behind at 80 m/s (0.625 s), closing 12 m/s: beyond STANDARD defend_s (0.6 s), within AGGRESSIVE (0.9 s).
    assert not threatened(50.0, 80.0, 12.0, 200.0, style=STANDARD)
    assert threatened(50.0, 80.0, 12.0, 200.0, style=AGGRESSIVE)


def test_race_drivers_aggressive_wires_style_and_keeps_default_identical():
    from f1sim.race.conduct import RacingDrivers
    from f1sim.race.drivers import RaceDrivers

    race_std = full_race("Spielberg", 4, 3)
    race_def = full_race("Spielberg", 4, 3)
    race_agg = full_race("Spielberg", 4, 3)
    std = RaceDrivers(race_std, fast=True)
    default = RaceDrivers(race_def, fast=True, aggressive=False)
    agg = RaceDrivers(race_agg, fast=True, aggressive=True)
    assert std._style == STANDARD and default._style == STANDARD and agg._style == AGGRESSIVE
    np.testing.assert_array_equal(std.pace, default.pace)
    assert not np.array_equal(std.pace, agg.pace)
    np.testing.assert_array_equal(std.act(), default.act())
    race_cond = full_race("Spielberg", 4, 3)
    cond = RacingDrivers(race_cond, RaceControl(race_cond), fast=True, aggressive=True)
    assert cond._style == AGGRESSIVE
