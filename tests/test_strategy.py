"""Stint model, best plan, and the call to pit or stay."""
from dataclasses import replace
from itertools import combinations, product

import numpy as np
import pytest

from f1sim.car.condition_params import HARD, INTERMEDIATE, MEDIUM, SOFT, WET
from f1sim.race.strategy import (ACTIONS, OBSERVATION, PACES, SLICKS, CompoundPace, Situation, StintModel, action_of,
                                 allowed, best_plan, decide, decision_of, fit_model, observe, wet_lap)

MODEL = StintModel()
# Tyres that wear out within a few laps, so that small races need real choices.
SHORT = replace(MODEL, paces=(
    CompoundPace(-1.5, 0.4, 0.9, 2), CompoundPace(0, 0.6, 0.5, 3), CompoundPace(0.8, 0.9, 0.2, 5), *PACES[3:]))


def race_time(model, laps, pit_loss, tyres, stops, water, age=0):
    """Drive a plan lap by lap. `tyres`: one per stint; `stops`: laps done at each stop."""
    total, stint = 0.0, 0
    for lap in range(laps):
        if lap in stops:
            total, stint, age = total + pit_loss, stint + 1, 0
        total += model.lap_time(tyres[stint], age, model.fuel_per_lap * (laps - lap), water[lap])
        age += 1
    return float(total)


def brute_force(model, laps, pit_loss, choice, water, min_stops=0, start=None, age=0, used=()):
    """Fastest of every possible plan. `start`: the compound already on the car."""
    best, first = np.inf, 1 if start is None else 0
    for n in range(laps - first + 1):
        for stops in combinations(range(first, laps), n):
            for tyres in product(choice, repeat=n + (start is None)):
                tyres = tyres if start is None else (start, *tyres)
                raced = {*used, *tyres}
                if n >= min_stops and (len(raced) >= 2 or raced & {INTERMEDIATE, WET}):
                    best = min(best, race_time(model, laps, pit_loss, tyres, stops, water, age))
    return best


# --- stint model -------------------------------------------------------------------------------

def test_lap_time_adds_up():
    pace = PACES[MEDIUM]
    assert MODEL.lap_time("medium", 1) == pytest.approx(MODEL.base + pace.wear)
    assert MODEL.lap_time(MEDIUM, 0, fuel=10) == pytest.approx(MODEL.base + pace.warm_up + 10 * MODEL.fuel_cost)
    assert MODEL.lap_time(MEDIUM, 27) == pytest.approx(MODEL.base + 27 * pace.wear + 4 * pace.cliff)


def test_crossovers_are_at_the_published_lap_times():
    assert wet_lap(MEDIUM, 0.06) == pytest.approx(wet_lap(INTERMEDIATE, 0.06)) == pytest.approx(1.12, abs=0.01)
    assert wet_lap(INTERMEDIATE, 2.53) == pytest.approx(wet_lap(WET, 2.53), abs=0.002) == pytest.approx(1.18, abs=0.01)
    for water, fastest in ((0.0, MEDIUM), (0.04, MEDIUM), (0.1, INTERMEDIATE), (2.0, INTERMEDIATE), (3.0, WET)):
        assert min((MEDIUM, INTERMEDIATE, WET), key=lambda kind: wet_lap(kind, water)) == fastest


def test_water_is_found_back_from_the_lap_time():
    for kind, water in (("medium", 0.05), ("intermediate", 2.2)):
        assert MODEL.water_from_pace(kind, wet_lap(kind, water)) == pytest.approx(water)
    assert MODEL.water_from_pace("medium", 0.99) == 0


def test_fit_finds_the_numbers_that_made_the_laps():
    true = replace(MODEL, base=66.0, fuel_cost=0.028, paces=(
        CompoundPace(-0.4, 0.5, 0.12, 15), CompoundPace(0, 0.9, 0.07, 25), CompoundPace(0.6, 1.3, 0.03, 40), *PACES[3:]))
    rows = [(kind, age, start - 1.5 * age) for kind in SLICKS for start in (100, 60) for age in range(30)]
    kind, age, fuel = map(np.array, zip(*rows))
    seconds = [float(true.lap_time(*row)) for row in rows]
    found = fit_model(kind, age, fuel, seconds)
    assert (found.base, found.fuel_cost) == pytest.approx((66.0, 0.028))
    for a, b in zip(found.paces, true.paces):
        assert (a.offset, a.warm_up, a.wear) == pytest.approx((b.offset, b.warm_up, b.wear), abs=1e-8)


def test_fit_refuses_laps_that_cannot_tell_fuel_from_wear():
    age = np.arange(20)
    with pytest.raises(ValueError, match="fuel"):
        fit_model([MEDIUM] * 20, age, 100 - 1.5 * age, 80 + 0.01 * age)
    with pytest.raises(ValueError, match="medium"):
        fit_model([SOFT] * 20, age, 100 - 1.5 * age, 80 + 0.01 * age)


# --- best plan ---------------------------------------------------------------------------------

@pytest.mark.parametrize("pit_loss", [0.0, 1.0, 4.0, 20.0])
@pytest.mark.parametrize("min_stops", [0, 2])
def test_best_plan_equals_brute_force(pit_loss, min_stops):
    laps, water = 6, np.zeros(6)
    plan = best_plan(SHORT, laps, pit_loss, min_stops=min_stops)
    assert plan.time == pytest.approx(brute_force(SHORT, laps, pit_loss, SLICKS, water, min_stops))
    assert plan.time == pytest.approx(race_time(SHORT, laps, pit_loss, plan.compounds, plan.stops, water))
    assert len(plan.compounds) == len(plan.stops) + 1 > min_stops


@pytest.mark.parametrize("age, used", [(0, ()), (4, ()), (4, (HARD,))])
def test_best_plan_from_the_middle_of_a_race_equals_brute_force(age, used):
    water = np.zeros(6)
    plan = best_plan(SHORT, 6, 3.0, compound="medium", age=age, used=used)
    assert plan.time == pytest.approx(brute_force(SHORT, 6, 3.0, SLICKS, water, start=MEDIUM, age=age, used=used))
    assert plan.compounds[0] == MEDIUM or plan.stops[0] == 0


def test_best_plan_in_changing_weather_equals_brute_force():
    water = np.array([0.0, 0.04, 0.5, 3.5, 0.2])
    plan = best_plan(SHORT, 5, 3.0, water=water)
    assert plan.time == pytest.approx(brute_force(SHORT, 5, 3.0, range(5), water))


def test_a_dry_race_uses_two_compounds_and_dearer_stops_are_never_more_frequent():
    plans = [best_plan(MODEL, 70, loss) for loss in (0, 5, 10, 20, 40, 100)]
    stops = [len(p.stops) for p in plans]
    assert all(len(set(p.compounds)) >= 2 for p in plans)
    assert stops == sorted(stops, reverse=True) and stops[-1] == 1
    assert 1 <= stops[3] <= 3


def test_a_plan_that_breaks_the_rules_is_refused():
    with pytest.raises(ValueError, match="no legal plan"):
        best_plan(MODEL, 1, 20)
    with pytest.raises(ValueError, match="no legal plan"):
        best_plan(MODEL, 20, 20, compounds=("soft",))
    assert best_plan(MODEL, 1, 20, two_compounds=False).compounds == (SOFT,)


@pytest.mark.parametrize("bad", [dict(laps=0), dict(laps=2.5), dict(pit_loss=-1), dict(pit_loss=np.nan),
                                 dict(water=-1), dict(water=[0, 0]), dict(compounds=("ultra",)), dict(min_stops=-1),
                                 dict(compound="soft", age=-1)])
def test_best_plan_refuses_impossible_input(bad):
    with pytest.raises(ValueError):
        best_plan(MODEL, **{"laps": 10, "pit_loss": 20, **bad})


# --- decide ------------------------------------------------------------------------------------

def at(**changes):
    return Situation(**{**dict(compound=MEDIUM, age=10, laps_left=20, pit_loss=22.0, used=(SOFT,)), **changes})


def test_nobody_pits_after_the_last_lap():
    assert not decide(at(laps_left=0, used=())).pit


def test_the_last_lap_is_the_last_chance_for_a_second_compound():
    call = decide(at(laps_left=1, used=()))
    assert call.pit and call.compound != MEDIUM
    assert not decide(at(laps_left=1)).pit


def test_worn_out_tyres_are_changed_unless_the_flag_is_near():
    assert decide(at(age=45, laps_left=20)).pit
    assert not decide(at(age=30, laps_left=1)).pit


def test_the_decision_follows_the_best_plan():
    """Driving a race by asking every lap gives the time of the plan made at the start."""
    laps, loss = 40, 20.0
    plan = best_plan(MODEL, laps, loss, compound="medium")
    tyre, age, used, stops, tyres = MEDIUM, 0, (), [], [MEDIUM]
    for lap in range(1, laps):
        age += 1
        call = decide(Situation(tyre, age, laps - lap, loss, used), MODEL)
        if call.pit:
            used, tyre, age = (*used, tyre), call.compound, 0
            stops.append(lap)
            tyres.append(tyre)
    assert race_time(MODEL, laps, loss, tyres, stops, np.zeros(laps)) == pytest.approx(plan.time)


def test_a_car_just_ahead_or_behind_brings_a_due_stop_forward():
    earlier = {"gap_ahead": 0, "gap_behind": 0}
    for age in range(5, 45):
        now = at(age=age, laps_left=50 - age, used=())
        alone = decide(now)
        for gap in earlier:
            close = decide(replace(now, **{gap: 0.2}))
            assert close.pit or not alone.pit
            assert decide(replace(now, **{gap: 15.0})).pit == alone.pit
            if close.pit and not alone.pit:
                earlier[gap] += 1
                assert close.reason in ("undercut the car ahead", "cover the car behind")
    assert min(earlier.values()) > 0


def test_a_stop_that_is_due_waits_while_it_costs_more_and_is_made_while_it_costs_less():
    """A full lane, the team mate in the box or a safety car change the cost of a stop now, not that of a later one."""
    usual = [decide(at(age=age, laps_left=50 - age, used=(), pit_loss_later=22.0)).pit for age in range(5, 45)]
    dearer = [decide(at(age=age, laps_left=50 - age, used=(), pit_loss=24.0, pit_loss_later=22.0)).pit for age in range(5, 45)]
    cheaper = [decide(at(age=age, laps_left=50 - age, used=(), pit_loss=12.0, pit_loss_later=22.0)).pit for age in range(5, 45)]
    assert usual == [decide(at(age=age, laps_left=50 - age, used=())).pit for age in range(5, 45)]
    assert cheaper.index(True) < usual.index(True) < dearer.index(True)


def test_tyres_follow_the_weather():
    assert not decide(at(water=0.03)).pit
    assert decide(at(water=0.3)).compound == INTERMEDIATE
    assert decide(at(water=3.5)).compound == WET
    assert decide(at(compound=INTERMEDIATE, water=0.0)).compound in SLICKS
    assert decide(at(compound=WET, water=0.3)).compound == INTERMEDIATE


def test_a_shower_in_the_last_lap_is_not_worth_a_stop():
    assert not decide(at(water=0.3, laps_left=1)).pit


def test_rain_on_its_way_counts():
    coming, leaving = (decide(at(water=0.08, water_trend=trend)) for trend in (0.02, -0.02))
    assert coming.gain > leaving.gain
    assert not leaving.pit


@pytest.mark.parametrize("bad", [dict(compound=7), dict(age=-1), dict(laps_left=np.nan), dict(gap_ahead=np.nan),
                                 dict(gap_behind=-1), dict(water=-0.1), dict(pit_loss=np.inf), dict(used=("x",))])
def test_a_situation_is_checked(bad):
    with pytest.raises(ValueError):
        at(**bad)


# --- learning interface ------------------------------------------------------------------------

def test_the_observation_has_a_fixed_size_and_range():
    for now in (at(), at(laps_left=0, gap_ahead=0.0, water=19.0, water_trend=-9.0), at(ahead=("hard", 90))):
        seen = observe(now, 50)
        assert seen.shape == (len(OBSERVATION),) and seen.dtype == np.float32
        assert np.all(np.abs(seen) <= 1)
    assert observe(at(), 50)[OBSERVATION.index("on_medium")] == 1
    assert observe(at(used=()), 50)[OBSERVATION.index("rule_met")] == 0


def test_actions_and_decisions_translate_both_ways():
    for number in range(len(ACTIONS)):
        assert action_of(decision_of(number)) == number
    assert not decision_of(0).pit and decision_of(1).compound == SOFT
    with pytest.raises(ValueError):
        decision_of(len(ACTIONS))
    np.testing.assert_array_equal(allowed(at()), True)
    np.testing.assert_array_equal(allowed(at(laps_left=0)), [True] + [False] * 5)


@pytest.mark.parametrize("track", ["Monza", "MexicoCity", "Montreal", "Monaco", "Sakhir", "Spielberg"])
def test_tyre_plan_lives_and_hard_wear_are_not_inverted_by_warmup(track):
    from f1sim.race.tyre_plans import stint_model

    soft, medium, hard = stint_model(track, 80.0).paces[:3]
    assert soft.life <= medium.life <= hard.life
    assert soft.wear > medium.wear > hard.wear > 0.005
