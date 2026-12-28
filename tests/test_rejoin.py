"""What a stop costs: the slow road counts once, traffic holds a car up, sets run out, and nobody stops twice behind one safety car."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.car.condition_params import HARD, MEDIUM, SOFT
from f1sim.race.control import ControlParams, RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.realism import Realism
from f1sim.race.rejoin import SLOW_LAPS, held_up, pass_rate, traffic
from f1sim.race.stint_search import MAX_SET_LAPS
from f1sim.race.strategy import EXTRA_STOP_S, Decision, Situation, StintModel, best_plan, decide
from f1sim.race.tyre_plans import stint_model

CREW = Realism(pit_crew=True)
MODEL = StintModel()


def at(**changes):
    return Situation(**{**dict(compound=MEDIUM, age=10, laps_left=20, pit_loss=22.0, used=(SOFT,)), **changes})


# --- the strategist -----------------------------------------------------------------------------------------------

def test_an_extra_stop_needs_a_real_gain():
    """Tyres of a few laps, a cheap stop, and no stop due: a second or two is within the error of the model."""
    model = stint_model("Silverstone", 87.0)
    calls = [decide(at(age=8, laps_left=15, pit_loss=float(loss), pit_loss_later=40.0), model) for loss in np.arange(0.0, 20.0, 0.25)]
    assert not any(c.to_come for c in calls)
    assert any(0 < c.gain < EXTRA_STOP_S for c in calls) and calls[0].pit
    assert all(c.pit == (c.gain > EXTRA_STOP_S) for c in calls)


def test_laps_behind_the_safety_car_neither_wear_tyres_nor_reward_new_ones():
    model = stint_model("Silverstone", 87.0)
    now = at(age=4, laps_left=25, pit_loss=6.0, pit_loss_later=22.0, can_fit=(MEDIUM,))
    assert decide(replace(now, slow_laps=3, spared=2.0), model).gain < decide(now, model).gain - 2.0


def test_no_set_is_planned_twice_when_one_is_left():
    model = stint_model("Lusail", 85.0)
    base = at(compound=MEDIUM, age=20, laps_left=55, used=(), pit_loss=10.0)
    from f1sim.race.strategy import _compare

    free, _ = _compare(base, model)
    short, stay = _compare(replace(base, sets=(1, 1, 1, 0, 0), can_fit=(SOFT, MEDIUM, HARD)), model)
    assert max(free.compounds.count(k) for k in range(3)) > 1
    assert max(short.compounds.count(k) for k in range(3)) == 1
    assert max(stay.compounds[1:].count(k) for k in range(3)) == 1
    assert short.time > free.time


def test_a_set_may_do_25_laps_in_lusail_only():
    assert MAX_SET_LAPS == {"Lusail": 25}
    model = stint_model("Lusail", 85.0)
    plan = best_plan(model, 57, 60.0, max_laps=25)
    assert max(np.diff([0, *plan.stops, 57])) <= 25 and len(plan.stops) == 2
    assert len(best_plan(model, 57, 60.0).stops) == 1
    call = decide(at(age=25, laps_left=10, max_age=25, pit_loss=60.0), model)
    assert call.pit and call.reason == "the set has done its laps"
    assert not decide(at(age=24, laps_left=1, max_age=25, pit_loss=60.0), model).pit
    assert not decide(at(age=25, laps_left=10, pit_loss=60.0), model).pit


def test_the_pit_wall_in_lusail_knows_the_limit():
    race = full_race("Lusail", 2, 57, realism=CREW)
    assert race.pits.situation(0).max_age == 25
    assert full_race("Monza", 2, 53, realism=CREW).pits.situation(0).max_age is None


# --- the price of traffic -----------------------------------------------------------------------------------------

def price(loss=20.0, gap=(5.0,), faster=(1.5,), stays=(True,), laps=20, rate=0.12, **more):
    return float(traffic([loss], np.array([gap]), np.array([faster]), np.array(stays), [laps], rate, **more)[0])


def test_traffic_costs_nothing_on_a_free_road_and_more_with_every_car():
    assert price(gap=(25.0,)) == 0 and price(gap=(0.0,)) == 0
    assert 0 < price() < price(gap=(5.0, 6.0), faster=(1.5, 1.5), stays=(True, True))


def test_stuck_tyres_lose_no_more_than_they_would_have_gained():
    many = price(gap=tuple(range(1, 16)), faster=(1.5,) * 15, stays=(False,) * 15, laps=4)
    assert many == pytest.approx(1.5 * 4)


def test_a_car_that_still_has_to_stop_is_in_the_way_for_a_few_laps_only():
    assert price(gap=(19.0,), stays=(False,)) < price(gap=(19.0,))
    assert price(gap=(2.0,), stays=(False,)) == 0      # 18 s in front: gone before this car is there


def test_passing_is_harder_in_monaco_than_in_monza():
    monaco, monza = pass_rate("Monaco", 3337.0), pass_rate("Monza", 5793.0)
    assert monaco < 0.25 * monza
    assert held_up(1.0, monaco) > 4 * held_up(1.0, monza) > 4


def test_the_circuits_all_have_a_figure():
    from f1sim.race.rejoin import OVERTAKES
    from f1sim.race.tyre_plans import PLANS

    assert set(OVERTAKES) == set(PLANS)


# --- in a race ---------------------------------------------------------------------------------------------------

def test_the_slow_road_is_counted_once():
    race = full_race("Spielberg", 1, 9, realism=CREW)
    pits = race.pits
    green = pits.situation(0).pit_loss
    pits.neutral_share[:] = 0.7
    assert green - pits.situation(0).pit_loss == pytest.approx(pits.road_time * (1 / 0.7 - 1))
    assert pits.situation(0).pit_loss_later[0] == pytest.approx(green)


def lined_up(gap_m: float, cars: int = 6, laps: int = 40, track: str = "Silverstone"):
    race = full_race(track, cars, laps, realism=CREW)
    lap = race.sim.tracks[0].length
    for c in range(cars):
        race.place(c, 10 * lap + 3000.0 - gap_m * c, 0.0, 50.0)
    race.order = race._order()
    race.pits.wall.due[:] = False
    race.pits.used = [(SOFT if race.sim.condition.state.compound[c] != SOFT else HARD,) for c in range(cars)]
    return race


def test_a_stop_in_front_of_a_dense_field_costs_more_than_one_with_a_gap_behind():
    dense, free = lined_up(100.0), lined_up(3000.0 / 5)
    assert dense.pits.situation(0).pit_loss > free.pits.situation(0).pit_loss + 2
    assert dense.pits.situation(5).pit_loss == pytest.approx(free.pits.situation(5).pit_loss)


def test_behind_the_safety_car_only_places_are_lost():
    race = lined_up(60.0, track="Spielberg")
    race.pits.neutral_share[:] = 0.62
    race.pits.wall._slow_since = 0.0
    race.pits.wall.queues = True
    last, first = race.pits.situation(5).pit_loss, race.pits.situation(0).pit_loss
    assert last == 0 and first > 5 * 1.5


def test_nobody_stops_twice_in_one_slow_down_unless_the_road_changed():
    race = lined_up(100.0, cars=2)
    pits, wall = race.pits, race.pits.wall
    say = []
    pits._strategist = lambda now, model: say[0]

    def ask():
        pits.calls[:] = -1
        pits._asked[:] = False
        lap = race.sim.tracks[0].length
        race.place(0, 12 * lap + (pits.lane.entry_s - 300.0) % lap, 0.0, 50.0)
        pits.before_step()
        return pits.calls[0]

    def slow(share):
        pits.neutral_share[:] = share
        wall.update(np.zeros(2))

    say.append(Decision(SOFT, 9.0, "fastest to the flag"))
    slow(0.62)
    assert ask() == SOFT
    wall.served(0)
    assert ask() == -1
    say[0] = Decision(3, 9.0, "the track suits other tyres")
    assert ask() == 3
    say[0] = Decision(SOFT, 9.0, "fastest to the flag")
    slow(1.0)
    assert ask() == SOFT
    slow(0.7)
    assert ask() == SOFT


def test_slow_laps_spare_the_tyres():
    race = lined_up(100.0, cars=2)
    wall, lap = race.pits.wall, race.pits._lap
    race.pits.neutral_share[:] = 0.62
    for _ in range(3):
        wall.update(np.full(2, lap))
    assert 1.0 < wall.spared[0] < 3.0
    race.pits._fitted_at[0] = 12
    wall.update(np.zeros(2))
    assert wall.spared[0] == 0 and wall.spared[1] > 1


def test_a_car_may_ask_in_the_very_step_in_which_the_safety_car_comes_out():
    wall = lined_up(60.0, cars=2).pits.wall
    wall.queues = True                      # race control has said so, and the pit wall has not looked at the road since
    assert not wall.slow and wall.slow_laps(0.6) == SLOW_LAPS


def test_race_control_tells_the_pit_wall_when_the_field_queues():
    race = lined_up(100.0)
    control = RaceControl(race, ControlParams())
    control._send_safety_car(race.distance)
    control.update()
    assert race.pits.wall.queues and (race.pits.neutral_share < 1).all()
