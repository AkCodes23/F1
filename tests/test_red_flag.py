"""Stopping a race and starting it again."""
import numpy as np
import pytest

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import GREEN, ControlParams, RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.pit_box import SETS
from f1sim.race.realism import NOTHING, Realism
from f1sim.race.red_flag import RED, StoppableControl, race_control
from f1sim.sim.weather import Sky


def field(distances, laps=12, realism=Realism(red_flags=True, starts=True, pit_crew=True), speed=55.0):
    race = full_race("Spielberg", len(distances), laps, realism=realism)
    lap = race.sim.tracks[0].length
    for c, d in enumerate(distances):
        race.place(c, d * lap, 0.0, speed)
    control = race_control(race)
    return race, control, RacingDrivers(race, control, pace=np.linspace(0.97, 0.94, len(distances)), fast=True)


def run(race, control, drivers, until, limit_s=500.0):
    end = race.t + limit_s
    while race.t < end and not until():
        race.step(drivers.act())
        control.update()
    return until()


@pytest.fixture(scope="module")
def stopped():
    """Five cars, the fourth two laps down and the fifth one. What was true at the flag, on the grid and after the restart."""
    race, control, drivers = field([5.24, 5.22, 5.18, 3.20, 4.16])
    run(race, control, drivers, lambda: race.t > 3.0)
    control.stop("test")
    then = {"order": race.order.position.copy(), "fuel": race.sim.condition.state.fuel.copy(), "d": race.distance.copy()}
    waits = run(race, control, drivers, lambda: control._parked.all() and not race.sim.v.any())
    parked = {"lateral": race.sim.lateral.copy(), "s": race.sim.s.copy(), "t": race.t}
    lights = run(race, control, drivers, lambda: race.starts.waiting)
    grid = {"d": race.distance.copy(), "fuel": race.sim.condition.state.fuel.copy(), "still": not race.sim.v.any(),
            "laps_on_tyres": race.sim.condition.state.tyre_laps.copy(), "laps": race.sim.laps.copy()}
    green = run(race, control, drivers, lambda: control.state == GREEN)
    restart = race.t
    run(race, control, drivers, lambda: race.t > restart + 25.0)
    return race, control, then, parked, grid, (waits, lights, green)


def test_the_cars_come_back_to_the_grid_in_their_order(stopped):
    race, _, then, parked, _, went = stopped
    slot = np.argsort(np.argsort(then["order"]))
    assert all(went)
    np.testing.assert_allclose(parked["s"], race.grid.s[slot], atol=0.5)
    np.testing.assert_allclose(parked["lateral"], race.grid.lateral[slot], atol=0.3)


def test_lapped_cars_get_one_lap_back_and_nobody_else_gains(stopped):
    race, _, then, _, grid, _ = stopped
    lap = race.sim.tracks[0].length
    down = np.round((grid["d"][0] - grid["d"]) / lap)
    assert down.tolist() == [0, 0, 0, 1, 0]
    assert np.array_equal(np.argsort(-grid["d"]), np.argsort(then["order"]))
    assert 0 < grid["d"][0] - then["d"][0] < lap


def test_they_get_new_tyres_and_no_fuel(stopped):
    _, _, then, _, grid, _ = stopped
    race = stopped[0]
    assert (race.pits.boxes.sets.sum(axis=1) == sum(SETS) - 2).all()  # the one at the start and the new one
    assert (grid["laps_on_tyres"] == 0).all() and (grid["fuel"] <= then["fuel"]).all() and grid["still"]


def test_after_the_lights_they_race_again_and_nobody_is_out(stopped):
    race, control, _, _, grid, _ = stopped
    said = [text for _, text in control.messages]
    assert said[0].startswith("RED FLAG") and "STANDING START" in said and said[-1] == "GREEN"
    assert not race.out.any() and (race.sim.v > 15).all() and not race.sim.held.any()
    assert ((race.distance - grid["d"]) > 1000).all()
    assert not race.pits.closed
    assert not control.time_penalty.any(), control.log


def test_wrecks_across_the_road_stop_the_race_and_one_beside_it_does_not():
    for across, stops in ((True, 1), (False, 0)):
        race, control, drivers = field([3.2, 3.18, 2.7, 2.7 if across else 2.24])
        for c, k in ((2, -0.5), (3, 0.5))[:2 if across else 1]:
            race.place(c, float(race.distance[c]), k * (race.sim.left[c] + race.sim.right[c]) / 2, 0.0)
        race.sim.heading[2:] += np.pi / 2 if across else 0.0
        race.out[2:] = True if across else [True, False]
        control._speed[2:] = 0.0  # they have stood there for a while
        run(race, control, drivers, lambda: race.t > 5.0)
        assert control.stops == stops, across


def test_a_car_that_stops_dead_and_is_out_stops_the_race():
    race, control, drivers = field([3.0, 2.9, 2.8])
    run(race, control, drivers, lambda: race.t > 1.0)
    race.sim.v[1], race.out[1] = 5.0, True
    control.update()
    assert control.state == RED and control.reason == "heavy crash"


def test_the_tyres_fitted_under_a_red_flag_count_for_the_rule_of_two_compounds():
    """Else a car gets the compound that it has raced on already and has to stop once more."""
    race, control, _ = field([7.2])
    for now in (0, 1):
        race.sim.condition.state.compound[0], race.pits.used[0] = now, ()
        control._service(0)
        assert race.sim.condition.state.compound[0] != now


def test_too_much_water_stops_it():
    race, control, drivers = field([3.0, 2.9])
    next(e for e in race.sim.effects if isinstance(e, Sky)).depth[:] = 8.0
    control.update()
    assert control.reason == "too much water"


def test_with_too_few_laps_left_the_race_ends():
    race, control, _ = field([3.0, 2.9, 2.8], laps=5)
    control.stop("test")
    assert race.finished and race.result() == [0, 1, 2] and control.state != RED


def test_without_the_feature_race_control_is_the_usual_one():
    race = full_race("Spielberg", 2, 3, realism=NOTHING)
    assert type(race_control(race)) is RaceControl
    race.realism = Realism(red_flags=True)
    assert isinstance(race_control(race), StoppableControl)
    assert type(race_control(race, ControlParams(neutralise=False))) is RaceControl


def test_red_flag_service_respects_remaining_tyre_sets():
    race, control, _ = field([7.2], laps=10)
    assert race.pits.boxes is not None
    now = int(race.sim.condition.state.compound[0])
    ranked = race.pits._ranked_tyres(8, (*race.pits.used[0], now))
    assert len(ranked) >= 2
    race.pits.boxes.sets[0, ranked[0]] = 0
    control._service(0)
    fitted = int(race.sim.condition.state.compound[0])
    assert fitted != ranked[0]
    assert (race.pits.boxes.sets[0] >= 0).all()


def test_red_flag_closes_pit_lane_and_prevents_duplicate_damage_calls():
    race, control, drivers = field([3.92, 3.80], laps=10)
    lap = race.sim.tracks[0].length
    race.place(0, 3 * lap + (race.pits.lane.entry_s - 350.0), 0.0, 55.0)
    race.damage.nose[0] = 1.0
    assert race.trouble.must_stop[0]
    control.stop("test")
    assert control.state == RED
    assert race.pits.closed is True
    for _ in range(10):
        race.pits.calls[~race.pits.inside] = -1
        race.pits.before_step()
        race.step(drivers.act())
        control.update()
    damage_logs = [entry for entry in race.pits.log if entry[2].reason == "damage"]
    assert damage_logs == []
    assert race.pits.calls[0] == -1
    control._go_green()
    assert race.pits.closed is False
