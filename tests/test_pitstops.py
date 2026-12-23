"""Pit stops in a race, and what a race hands to the weekend (race/pitstops.py, race/race.py)."""
import numpy as np
import pytest

from f1sim.car.condition_params import HARD, INTERMEDIATE, MEDIUM, SOFT, WET
from f1sim.race.drivers import RaceDrivers
from f1sim.race.race import Race
from f1sim.race.strategy import Decision, best_plan
from f1sim.race.weekend import Weekend
from f1sim.sim.weather import Sky, Weather


def call_at(lap_left, compound=HARD):
    """A strategist that stops once, when `lap_left` laps are left."""
    return lambda now, model: Decision(compound if now.laps_left == lap_left and not now.used else None, 0.0, "told to")


def race_with(strategist, cars=2, laps=3, start_m=300.0):
    race = Race("Spielberg", cars=cars, laps=laps, wearing=True, pits=True, fuel=20)
    race.pits._strategist = strategist
    length = race.sim.tracks[0].length
    for c in range(cars):
        race.place(c, distance=length - 900 - 40.0 * c, speed=55)
    return race


def drive(race, until, limit_s=120):
    drivers, seen = RaceDrivers(race), []
    while not until(race) and race.t < limit_s:
        race.step(drivers.act())
        seen.append((race.sim.v.copy(), race.pits.inside.copy(), race.pits._d.copy(), race.distance.copy()))
    assert until(race), f"not reached after {race.t:.0f} s"
    return seen


def test_a_called_car_gets_new_tyres_obeys_the_limit_and_rejoins():
    race = race_with(call_at(2))
    seen = drive(race, lambda r: r.pits.stops.min() == 1 and not r.pits.inside.any())
    lane, sim = race.pits.lane, race.sim
    assert race.sim.condition.state.compound.tolist() == [HARD, HARD] and not race.out.any()
    assert len(race.pits.used[0]) == 1 and race.hits.sum() == 0
    for v, inside, d, _ in seen:
        limited = inside & (d > lane.limit_start + 3) & (d < lane.limit_end - 3)
        assert (v[limited] <= lane.speed_limit + 0.6).all()
    distance = np.array([row[3] for row in seen])
    assert (np.diff(distance, axis=0) > -0.5).all() and np.diff(distance, axis=0).max() < 6
    for _ in range(40):
        race.step(RaceDrivers(race).act())
    assert not sim.off.any() and (sim.v > 15).all() and (sim.laps >= 1).all()


def test_a_stop_costs_about_what_the_strategist_is_told():
    race = race_with(lambda now, model: Decision(None, 0.0, ""), cars=1)
    end = race.sim.tracks[0].length + 900
    drive(race, lambda r: r.distance[0] > end)
    stayed = race.t
    race = race_with(call_at(2), cars=1)
    drive(race, lambda r: r.distance[0] > end)
    assert race.t - stayed == pytest.approx(race.pits.pit_loss, abs=4.0)


def test_places_that_change_through_a_stop_are_not_overtakes():
    race = race_with(lambda now, model: Decision(None, 0.0, ""), cars=3)
    race.pits.calls[0] = HARD
    places = [race.order.position.copy()]
    drive(race, lambda r: places.append(r.order.position.copy()) or r.pits.stops[0] == 1 and not r.pits.inside.any())
    assert places[0].tolist() == [1, 2, 3] and places[-1][0] == 3
    moves = [(np.diff(p) != 0).any() for p in zip(places, places[1:])]
    assert any(moves) and race.passes[0] == 0
    on_road = int(places[-1][1] > places[-1][2])  # the third may have passed the second on the road
    assert race.passes.sum() == on_road


def test_start_tyres_are_chosen_to_be_driven_on():
    """Mediums that come off before the first lap would satisfy the rules for nothing and bring every car in on lap 1."""
    race = Race("Spielberg", cars=3, laps=10, wearing=True, pits=True, fuel=20)
    pits = race.pits
    assert pits._ranked_tyres(10)[0] == SOFT
    plan = best_plan(pits.model, 10, pits.pit_loss, compound=MEDIUM, at_once=False)
    assert plan.compounds[0] == MEDIUM and plan.stops[0] >= 1


def test_a_car_that_is_called_in_gets_the_second_compound_that_it_still_needs():
    race = Race("Spielberg", cars=1, laps=10, wearing=True, pits=True, fuel=20)
    race.sim.condition.state.compound[0] = SOFT
    for laps_left in (1, 5):
        assert race.pits._best_tyre(0, laps_left) != SOFT
    race.pits.used[0] = (MEDIUM,)
    assert race.pits._best_tyre(0, 1) == SOFT


def test_team_mates_queue_for_one_box():
    race, team = race_with(call_at(2), cars=9), [0, 8]  # eight teams, so the second cars start at 8
    race.pits.own_call[1:8] = True  # nobody calls the others in
    race.place(1, distance=race.distance[8], speed=55)
    race.place(8, distance=race.distance[0] - 40.0, speed=55)
    seen = drive(race, lambda r: r.pits.stops[team].min() == 1)
    both = [d[team] for _, inside, d, _ in seen if inside[team].all()]
    assert both and min(abs(d[0] - d[1]) for d in both) > 5


def test_cars_of_different_teams_have_boxes_of_their_own():
    race = race_with(call_at(2), cars=8)
    assert len({race.pits._box(c) for c in range(8)}) == 8


def test_laps_after_the_flag_do_not_count():
    race = Race("Spielberg", cars=2, laps=1)
    length = race.sim.tracks[0].length
    race.place(0, distance=length - 20, lateral=2.0, speed=60)
    race.place(1, distance=length - 60, lateral=-2.0, speed=60)
    while not race.finished and race.t < 10:
        race.step(np.zeros((2, 2)))
    race.sim.travelled[1] += 0.7 * length
    assert race.laps_done.tolist() == [1, 1] and race.result() == [0, 1]


def test_qualifying_order_sets_the_grid_and_the_result_gives_points():
    order = [2, 0, None, 1]
    race = Race("Spielberg", cars=3, laps=1, order=order)
    assert race.order.position.tolist() == [2, 3, 1]
    with pytest.raises(ValueError, match="every car once"):
        Race("Spielberg", cars=3, order=[0, 1, 1])
    weekend = Weekend(2025, {0: "A", 1: "A", 2: "B"}, laps=1)
    qualifying = weekend.start_qualifying(0.0)
    qualifying.finish()
    length = race.sim.tracks[0].length
    for c, behind in ((2, 20), (0, 60), (1, 100)):
        race.place(c, distance=length - behind, lateral=2.0 * (c - 1), speed=60)
    while not race.finished and race.t < 10:
        race.step(np.zeros((3, 2)))
    points = weekend.finish("race", race.result(), race.laps_done, fastest_lap=race.fastest_lap)
    assert points[2] > points[0] > points[1]


def test_pit_stops_need_tyres_that_wear():
    with pytest.raises(ValueError, match="wearing"):
        Race("Spielberg", cars=2, pits=True)


def test_cars_on_slicks_come_in_for_intermediates_and_stay_on_the_wet_road():
    race = Race("Spielberg", cars=2, laps=9, wearing=True, pits=True, fuel=20, effects=[Sky(Weather(water=0.15, rain=2.0))])
    length = race.sim.tracks[0].length
    for c in range(2):
        race.sim.fit(c, fuel=20, compound="medium")
        race.place(c, distance=length - 900 - 60.0 * c, speed=25)
    drivers = RaceDrivers(race)
    while race.t < 90:
        race.step(drivers.act())
    assert race.sim.condition.state.compound.tolist() == [INTERMEDIATE, INTERMEDIATE]
    assert race.pits.stops.tolist() == [1, 1] and not race.out.any()
    assert (race.distance > 1.4 * length).all()


def start_tyres(**weather):
    race = Race("Spielberg", cars=16, laps=6, wearing=True, pits=True, fuel=12.0, effects=[Sky(Weather(**weather))])
    return set(race.pits.choose_start_tyres(6))


def test_rain_that_has_just_begun_puts_treaded_tyres_on_the_grid():
    assert start_tyres(rain=10.0) <= {INTERMEDIATE, WET}
    assert start_tyres(rain=0.0) <= {SOFT, MEDIUM, HARD}


def test_a_road_that_is_already_wet_puts_treaded_tyres_on_the_grid():
    assert start_tyres(water=3.0) <= {INTERMEDIATE, WET}


def test_the_strategist_is_told_that_the_road_gets_wetter():
    race = Race("Spielberg", cars=2, laps=6, wearing=True, pits=True, fuel=12.0, effects=[Sky(Weather(rain=10.0))])
    assert race.pits.situation(0).water_trend > 0.05
    dry = Race("Spielberg", cars=2, laps=6, wearing=True, pits=True, fuel=12.0, effects=[Sky(Weather())])
    assert dry.pits.situation(0).water_trend == 0


def test_safety_car_and_vsc_lower_current_pit_loss_without_changing_future_pit_loss():
    from dataclasses import replace
    from f1sim.race.control import SAFETY_CAR, VSC, RaceControl
    from f1sim.race.strategy import decide

    race = Race("Spielberg", cars=2, laps=20, wearing=True, pits=True, fuel=30.0)
    control = RaceControl(race)
    green = race.pits.situation(0)
    assert green.pit_loss == pytest.approx(green.pit_loss_later[0])

    control.state = VSC
    control._instruct()
    vsc = race.pits.situation(0)
    assert vsc.pit_loss < green.pit_loss - 1.0
    assert vsc.pit_loss_later[0] == pytest.approx(green.pit_loss_later[0])

    control.state = SAFETY_CAR
    control.timed[:] = True
    control._instruct()
    sc = race.pits.situation(0)
    assert sc.pit_loss <= vsc.pit_loss
    assert sc.pit_loss_later[0] == pytest.approx(green.pit_loss_later[0])

    # Under green a slightly used soft stays out, under a deep SC discount stopping pays off.
    race.sim.condition.state.compound[0] = SOFT
    race.pits._fitted_at[0] = -8.0
    race.distance[0] = 0.0
    assert not decide(replace(green, age=8, laps_left=12), race.pits.model).pit
    assert decide(replace(sc, age=8, laps_left=12, pit_loss=green.pit_loss - 10.0), race.pits.model).pit


def test_closed_pit_lane_skips_strategist_and_damage_calls():
    from f1sim.sim.damage import Damage

    calls = []

    def counting_strategist(now, model):
        calls.append(now)
        return Decision(None, 0.0, "")

    race = Race("Spielberg", cars=1, laps=5, wearing=True, pits=True, fuel=20, effects=[Damage()])
    race.pits._strategist = counting_strategist
    race.place(0, distance=race.pits.lane.entry_s - 350.0, speed=55.0)
    race.damage.nose[0] = 1.0
    assert race.trouble.must_stop[0]

    race.pits.closed = True
    for _ in range(5):
        race.pits.before_step()
    assert calls == []
    assert race.pits.calls[0] == -1
    assert race.pits.log == []

    race.pits.closed = False
    race.pits.before_step()
    assert len(calls) == 1
    assert race.pits.calls[0] >= 0
    assert len(race.pits.log) == 1 and race.pits.log[0][2].reason == "damage"
