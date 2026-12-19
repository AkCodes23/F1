"""The joined race: grid, slipstream, contact, DRS rule, order and drivers that cope with traffic."""
import numpy as np
import pytest

from f1sim.race.race import HARD_HIT, Race
from f1sim.race.drivers import RaceDrivers
from f1sim.sim.dynamics import COND

COAST = lambda n: np.zeros((n, 2))


def put(race, car, s, lateral=0.0, speed=50.0):
    """Place a car in the middle of a race, keeping its race distance in step."""
    race.place(car, distance=s, lateral=lateral, speed=speed)


def test_the_field_starts_on_the_grid_in_order():
    race = Race("Monza", cars=22)
    assert race.order.position.tolist() == list(range(1, 23))
    np.testing.assert_allclose(-np.diff(race.distance), 8.0, atol=1e-6)
    assert not race.sim.off.any() and (race.sim.v == 0).all()


def test_order_follows_distance_and_the_finish_line_is_not_a_lap_at_the_start():
    race = Race("Spielberg", cars=2)
    put(race, 0, 500.0)
    put(race, 1, 600.0)
    race.step(COAST(2))
    assert race.order.position.tolist() == [2, 1] and race.order.laps.tolist() == [0, 0]


def test_a_following_car_has_less_drag_and_downforce():
    race = Race("Monza", cars=2)
    put(race, 0, 700.0)
    put(race, 1, 685.0)
    race.step(COAST(2))
    cond = race.sim.cond
    assert cond[1, COND["drag"]] < 0.9 and cond[1, COND["lift_front"]] < 0.95
    assert cond[0, COND["drag"]] == pytest.approx(1.0)


def test_cars_that_touch_are_pushed_apart_and_stay_consistent_with_the_road():
    race = Race("Monza", cars=2)
    put(race, 0, 700.0, speed=40)
    put(race, 1, 693.0, speed=60)
    for _ in range(6):
        race.step(COAST(2))
    sim = race.sim
    assert race.hits[0] > 0 and race.hits[1] > 0
    assert np.hypot(sim.x[0] - sim.x[1], sim.y[0] - sim.y[1]) > 5.0
    track = sim.tracks[0]
    for c in range(2):
        found = track.project(sim.x[c], sim.y[c], hint_s=sim.s[c])
        assert sim.s[c] == pytest.approx(found.s, abs=0.05) and sim.lateral[c] == pytest.approx(found.lateral, abs=0.02)
        assert race.distance[c] % track.length == pytest.approx(sim.s[c], abs=0.05)


def test_a_hard_hit_ends_the_race_for_the_car_and_the_marshals_clear_it():
    race = Race("Monza", cars=3)
    put(race, 0, 700.0, speed=0)
    put(race, 1, 690.0, speed=10 + 2 * HARD_HIT)
    put(race, 2, 100.0, speed=0)
    for _ in range(10):
        race.step(COAST(3))
    assert race.out.tolist() == [True, True, False]
    assert race.order.position[2] == 1
    for _ in range(20 * 12):
        race.step(COAST(3))
    assert race.cleared.tolist() == [True, True, False]


def test_drs_needs_a_car_within_a_second_at_detection():
    race = Race("Monza", cars=3, laps=5)
    start, _ = race.zones[0]
    lap = race.sim.tracks[0].length
    detection = race.detection[0]
    for c, behind in enumerate((0.0, 40.0, 300.0)):  # 40 m at 70 m/s is 0.6 s
        race.place(c, distance=lap + detection - 5 - behind, lateral=0.0, speed=70.0)
    for _ in range(5 * 20):
        race.step(np.tile([0.0, 0.3], (3, 1)))
        if race.eligible[1, 0]:
            break
    assert not race.eligible[0, 0] and race.eligible[1, 0] and not race.eligible[2, 0]


def test_a_race_starts_and_runs_without_a_pile_up():
    race = Race("Spielberg", cars=22, laps=2, seed=0)
    drivers = RaceDrivers(race)
    for _ in range(20 * 100):
        race.step(drivers.act())
    assert race.out.sum() <= 3, f"{race.out.sum()} cars out"
    assert race.order.laps[race.order.position == 1][0] >= 1
    assert race.passes.sum() > 0


def test_a_faster_car_gets_past_a_slower_one():
    race = Race("Monza", cars=2, laps=3)
    put(race, 0, 400.0, speed=60)
    put(race, 1, 375.0, speed=60)
    drivers = RaceDrivers(race, pace=np.array([0.85, 1.0]))
    for _ in range(20 * 170):
        race.step(drivers.act())
    assert race.order.position.tolist() == [2, 1] and not race.out.any()


def test_the_race_ends_when_everyone_still_running_has_finished():
    race = Race("Spielberg", cars=2, laps=1)
    lap = race.sim.tracks[0].length
    race.place(0, distance=lap - 20, lateral=2.0, speed=60)
    race.place(1, distance=lap - 60, lateral=-2.0, speed=60)
    while not race.finished and race.t < 10:
        race.step(COAST(2))
    assert race.finished and race.result() == [0, 1]


def test_leaving_the_grid_is_not_a_lap_on_the_tyres():
    race = Race("Spielberg", cars=22, laps=2, wearing=True)
    drivers = RaceDrivers(race)
    while race.distance.min() < 10 and race.t < 60:
        race.step(drivers.act())
    assert race.distance.min() >= 10
    assert (race.sim.condition.state.tyre_laps == 0).all()
