"""Points and standings, checked against published results.

Results from the Wikipedia pages of the races and of the 2023 season, read on 2026-12-19.
"""
import pytest

from f1sim.race.points import (BANDS, RACE, SPRINT, QualifyingFormat, RaceResult, race_points, season_rules,
                               standings)

# Sao Paulo 2024, by car number: Verstappen won with the fastest lap
SAO_PAULO = (1, 31, 10, 63, 16, 4, 22, 81, 30, 44, 11, 87, 77, 14, 24)
SAO_PAULO_SPRINT = (4, 81, 16, 1, 55, 63, 10, 11, 30, 23)
# Suzuka 2022: 28 of 53 laps, full points. Zhou (24) had the fastest lap in 16th; Sainz and Albon stopped on lap 1
SUZUKA = (1, 11, 16, 31, 44, 5, 14, 63, 6, 4, 3, 18, 22, 20, 77, 24, 47, 10, 55, 23)
SUZUKA_LAPS = (28,) * 18 + (0, 0)
# Places in the 22 races of 2023, None where not classified. Both had 206 points with the sprints; Alonso was ahead
ALONSO = (3, 3, 3, 4, 3, 2, 7, 2, 5, 7, 9, 5, 2, 9, 15, 8, 6, None, None, 3, 9, 7)
LECLERC = (None, 7, None, 3, 7, 6, 11, 4, 2, 9, 7, 3, None, 4, 4, 4, 5, None, 3, None, 2, 2)


def result(cars=20, laps=60, planned=60, **details):
    return RaceResult(tuple(range(cars)), (laps,) * cars, planned, **details)


def scored(season, **details):
    return list(race_points(result(**details), season_rules(season)).values())


# ---------------------------------------------------------------- published results

def test_sao_paulo_2024_race_and_sprint():
    rules = season_rules(2024)
    race = race_points(RaceResult(SAO_PAULO, (69,) * 15, 69, fastest_lap=1), rules)
    sprint = race_points(RaceResult(SAO_PAULO_SPRINT, (24,) * 10, 24, sprint=True, fastest_lap=4), rules)
    assert race == {1: 26, 31: 18, 10: 15, 63: 12, 16: 10, 4: 8, 22: 6, 81: 4, 30: 2, 44: 1}
    assert sprint == {4: 8, 81: 7, 16: 6, 1: 5, 55: 4, 63: 3, 10: 2, 11: 1}


def test_suzuka_2022_gave_full_points_but_would_not_a_year_later():
    suzuka = RaceResult(SUZUKA, SUZUKA_LAPS, 53, fastest_lap=24)
    assert tuple(race_points(suzuka, season_rules(2022)).values()) == RACE
    assert tuple(race_points(suzuka, season_rules(2023)).values()) == (19, 14, 12, 10, 8, 6, 4, 3, 2, 1)
    assert 55 not in suzuka.classified and 10 in suzuka.classified


def season_of(*careers):
    """One result per race with these cars at their places and other cars on the rest."""
    for places in zip(*careers):
        at = {place: car for car, place in enumerate(places) if place}
        order = tuple(at.get(i, 100 + i) for i in range(1, 21))
        out = tuple(car for car, place in enumerate(places) if not place)
        yield RaceResult(order + out, (50,) * 20 + (0,) * len(out), 50)


def test_alonso_beat_leclerc_in_2023_on_third_places():
    rules, races = season_rules(2023), list(season_of(ALONSO, LECLERC))
    alone = {s.name: s.points for s in standings(races, rules)}
    level = standings(races, rules, adjust={0: 206 - alone[0], 1: 206 - alone[1]})  # sprints, fastest lap
    first, second = [s for s in level if s.name in (0, 1)]
    assert (first.name, second.name) == (0, 1) and first.points == second.points == 206
    assert first.places[:3] == (0, 3, 5) and second.places[:3] == (0, 3, 3)
    assert first.position + 1 == second.position


# ---------------------------------------------------------------- shortened races

@pytest.mark.parametrize("laps, band", [(60, 0), (45, 0), (44, 1), (30, 1), (29, 2), (15, 2), (14, 3), (2, 3)])
@pytest.mark.parametrize("season", [2023, 2024, 2025, 2026])
def test_the_share_of_the_distance_decides_the_scale(season, laps, band):
    assert tuple(scored(season, laps=laps)) == BANDS[band][1]


@pytest.mark.parametrize("season", [2023, 2026])
def test_no_points_without_two_laps_free_of_the_safety_car(season):
    assert scored(season, laps=1) == []
    assert scored(season, laps=40, green_laps=1) == []


def test_in_2022_only_a_race_that_was_stopped_for_good_is_reduced():
    assert tuple(scored(2022, laps=30)) == RACE
    assert tuple(scored(2022, laps=30, stopped=True)) == BANDS[1][1]


def test_a_sprint_gives_all_or_nothing():
    assert tuple(scored(2024, laps=12, planned=24, sprint=True)) == SPRINT
    assert scored(2024, laps=11, planned=24, sprint=True) == []


# ---------------------------------------------------------------- fastest lap, ties, classification

@pytest.mark.parametrize("season, car, laps, extra", [
    (2024, 9, 60, 1), (2024, 10, 60, 0), (2024, 9, 30, 1), (2024, 9, 29, 0), (2025, 9, 60, 0), (2026, 9, 60, 0)])
def test_the_fastest_lap_counts_until_2024_in_the_top_ten_after_half_distance(season, car, laps, extra):
    assert sum(scored(season, laps=laps, fastest_lap=car)) - sum(scored(season, laps=laps)) == extra


def test_a_dead_heat_shares_the_points_of_both_places():
    tie = result(tied=((1, 2),))
    points = race_points(tie, season_rules(2025))
    assert points[1] == points[2] == 16.5 and points[3] == 12
    assert (tie.places[1], tie.places[2], tie.places[3]) == (2, 2, 4)


def test_cars_need_ninety_percent_of_the_winners_laps_rounded_down():
    race = RaceResult((0, 1, 2), (57, 51, 50), 57)  # 90% of 57 is 51.3
    assert race.classified == (0, 1)


def test_a_car_that_stops_late_stays_ahead_of_lapped_finishers():
    race = RaceResult((0, 1, 2), (60, 58, 59), 60)  # car 2 stopped on the last lap
    assert race.classified == (0, 2, 1)


def test_a_disqualified_car_hands_its_place_on():
    race = result(cars=3, disqualified=frozenset({0}))
    assert race_points(race, season_rules(2025)) == {1: 25, 2: 18}


@pytest.mark.parametrize("wrong", [
    dict(order=(0, 0), laps=(5, 5)), dict(order=(0, 1), laps=(5,)), dict(order=(0,), laps=(6,)),
    dict(order=(0, 1, 2), laps=(5, 5, 5), tied=((0, 2),)), dict(order=(0,), laps=(5,), disqualified=frozenset({0}))])
def test_impossible_results_are_refused(wrong):
    with pytest.raises(ValueError):
        RaceResult(planned_laps=5, **wrong)


# ---------------------------------------------------------------- standings

def test_teams_add_up_both_cars():
    table = standings([result(cars=4)], season_rules(2025), {0: "A", 1: "B", 2: "B", 3: "A"})
    assert [(s.name, s.points, s.position) for s in table] == [("A", 37, 1), ("B", 33, 2)]


def test_sprints_give_points_but_no_places_for_countback():
    table = standings([result(cars=2), result(cars=2, sprint=True)], season_rules(2025))
    assert [(s.points, s.places) for s in table] == [(33, (1,)), (25, (0, 1))]


def test_a_full_tie_is_settled_by_qualifying_only_from_2026():
    races = [RaceResult((0, 1), (5, 5), 5), RaceResult((1, 0), (5, 5), 5)]
    poles = [(1, 0), (1, 0)]
    assert [(s.name, s.position) for s in standings(races, season_rules(2026), qualifying=poles)] == [(1, 1), (0, 2)]
    assert [s.position for s in standings(races, season_rules(2025), qualifying=poles)] == [1, 1]


# ---------------------------------------------------------------- season tables

@pytest.mark.parametrize("cars, out", [
    (20, (5, 5)), (22, (6, 6)), (24, (7, 7)), (21, (6, 5)), (10, (0, 0)), (3, (0, 0))])
def test_eliminations_leave_ten_cars(cars, out):
    assert QualifyingFormat().eliminated(cars) == out


def test_the_last_segment_is_a_minute_longer_in_2026():
    assert season_rules(2025).qualifying.minutes == (18, 15, 12)
    assert season_rules(2026).qualifying.minutes == (18, 15, 13)
    with pytest.raises(ValueError, match="known seasons"):
        season_rules(2021)
