"""Standing starts: lights, reaction, clutch."""
import numpy as np
import pytest

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.realism import Realism
from f1sim.race.starts import StartParams, Starts


def started(seed=0, cars=8, seconds=8.0, track="Monza", **params):
    race = full_race(track, cars, 3, seed=seed, realism=Realism(starts=True))
    control = RaceControl(race)
    drivers = RacingDrivers(race, control, fast=True)
    if params:
        race.t, race.sim.t[:] = 0.0, 0.0
        drivers.starts = race.starts = Starts(race, StartParams(**params))
    first, hundred = np.full(cars, np.nan), np.full(cars, np.nan)
    at = race.distance.copy()
    lights = []
    while race.t < seconds:
        lights.append(race.starts.lights)
        race.step(drivers.act())
        control.update()
        first = np.where(np.isnan(first) & (race.sim.v > 0.1), race.t, first)
        hundred = np.where(np.isnan(hundred) & (race.sim.v > 100 / 3.6), race.t, hundred)
    return race, first, hundred - first, race.distance - at, lights


def test_the_lights_come_on_one_by_one_and_the_clock_starts_when_they_go_out():
    race, first, *_, lights = started()
    assert [n for k, n in enumerate(lights) if k == 0 or n != lights[k - 1]] == [1, 2, 3, 4, 5, 0]
    assert lights.count(5) * race.sim.dt >= 1.2 - 0.051
    assert (first > 0.15).all() and (first < 0.45).all() and len(set(np.round(race.starts.reaction, 4))) == 8


def test_a_good_start_takes_as_long_to_100_as_the_published_ones():
    times = np.concatenate([started(seed, fails=0.0)[2] for seed in range(3)])
    assert 2.9 <= np.median(times) <= 3.3 and times.min() > 2.7 and times.max() < 3.6, times


def test_a_failed_start_loses_metres_and_nobody_gets_hit_or_goes_backwards():
    race, _, hundred, gained, _ = started(fails=1.0)
    good = started(fails=0.0)[3]
    assert (gained < good - 5).mean() > 0.6 and race.hits.sum() == 0 and (race.distance > 0).any()


def test_the_next_race_starts_differently_and_the_same_one_alike():
    one, same, other = (started(seed, seconds=0.5)[0].starts.reaction for seed in (3, 3, 4))
    assert np.array_equal(one, same) and not np.array_equal(one, other)


def test_a_person_reacts_for_themselves_but_not_before_the_lights():
    race = full_race("Monza", 2, 3, realism=Realism(starts=True))
    starts, full = Starts(race), np.tile([0.0, 1.0], (2, 1))
    before = starts.apply(full, by_hand=1)[:, 1]
    race.t = 0.05
    after = starts.apply(full, by_hand=1)[:, 1]
    assert (before == -1).all() and after[0] == -1 and after[1] > 0


def test_a_car_put_on_the_road_at_speed_is_not_held():
    race = full_race("Monza", 2, 3, realism=Realism(starts=True))
    race.place(0, 800.0, 0.0, 50.0)
    starts = Starts(race)
    assert race.t == 0 and starts.apply(np.ones((2, 2)))[0, 1] == 1


def test_impossible_starts_are_refused():
    for wrong in ({"fails": 2.0}, {"hold_s": (3.0, 1.0)}, {"launch": 0.0}, {"reaction_s": 0.1}):
        with pytest.raises(ValueError):
            StartParams(**wrong)
