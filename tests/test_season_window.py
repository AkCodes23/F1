"""A season raced in the window: the race on screen is the one of the weekend, and its result ends up in the season's file."""
import time

import numpy as np
import pytest

from f1sim.race.points import RACE, RaceResult
from f1sim.race.season import CALENDAR_2025, Entry, Round, RoundResult, Season, load, save
from f1sim.race.sessions import RealSimulator, field_of, new_entries, run_weekend
from f1sim.viewer.season_panel import SeasonPanel, rounds, tables
from f1sim.viewer.season_race import SeasonRace, open_season

TWO_ROUNDS = (Round(1, "Austrian Grand Prix", "Spielberg", "2025-06-29"), Round(2, "Styrian Grand Prix", "Spielberg", "2025-07-06"))


def simulator_of(season):
    return RealSimulator(field_of(season.entries, season.seed))


def drive_to_the_flag(session, most=6000):
    for _ in range(most):
        session.step()
        if session.kept:
            return
    raise AssertionError("the race did not end")


@pytest.fixture(scope="module")
def raced(tmp_path_factory):
    path = tmp_path_factory.mktemp("season") / "one.json"
    before = Season(2025, 1, 4, new_entries(4), TWO_ROUNDS)
    save(before, path)
    session = SeasonRace(path, say=lambda text: None)
    drive_to_the_flag(session)
    return path, before, session


def test_the_window_brings_the_same_result_as_the_season_without_a_window(raced):
    path, before, session = raced
    plain = run_weekend(simulator_of(before), TWO_ROUNDS[0], before.team_of, before.laps, before.seed)
    assert not session.trouble and load(path).rounds == (plain,) == session.season.rounds


def test_the_winner_has_the_points_of_the_real_table(raced):
    path, _, session = raced
    table = load(path).drivers()
    assert [line.points for line in table] == list(RACE[:4])
    assert table[0].name == session.control.classification()[0]


def test_r_goes_to_the_next_round_and_the_last_one_ends_the_season(raced):
    _, _, session = raced
    old = session.sim
    assert "Styrian" in session.message()
    session.restart()
    session.restart()   # pressing it again while it is coming changes nothing
    waited = time.monotonic() + 200
    while session.sim is old and time.monotonic() < waited:
        session.step()
        time.sleep(0.05)
    assert session.sim is not old and not session.kept and session.title == "Round 2 of 2: "
    grid = np.argsort(-session.race.distance)
    assert tuple(grid) == session.now.order


def test_a_window_without_a_season_file_begins_one(tmp_path):
    path = tmp_path / "deep" / "new.json"
    season = open_season(path, laps=3, cars=6)
    assert load(path) == season and season.laps == 3 and len(season.entries) == 6 and season.calendar == CALENDAR_2025
    assert open_season(path, laps=9, cars=2) == season      # one that exists goes on as it was begun
    with pytest.raises(ValueError):
        open_season(tmp_path / "other.json", laps=3, cars=40)


def played() -> Season:
    season = Season(2025, 5, 0, (Entry("A", "Ferrari"), Entry("B", "Audi"), Entry("C", "Ferrari"), Entry("D", "Audi")))
    race = lambda order, **more: RaceResult(order, (5,) * 4, 5, **more)
    season = season.record(RoundResult(1, (0, 1, 2, 3), race((0, 1, 2, 3))))
    return season.record(RoundResult(2, (0, 1, 2, 3), race((1, 0, 2, 3)), race((3, 1, 0, 2), sprint=True)))


def test_the_tables_show_points_what_the_last_round_brought_and_wins():
    drivers, teams = tables(played())
    assert [(line.name, line.points, line.more, line.wins) for line in drivers[:2]] == [("B", "50", "+32", 1), ("A", "49", "+24", 1)]
    assert [line.name for line in teams] == ["Ferrari", "Audi"] and teams[0].share == 1.0
    assert tables(Season(2025, 5, 0, played().entries)) == ([], [])


def test_the_calendar_names_winners_the_next_round_and_sprints():
    stops = rounds(played())
    assert [stop.winner for stop in stops[:3]] == ["A", "B", ""] and [stop.next for stop in stops[:4]] == [False, False, True, False]
    assert stops[1].sprint and stops[0].name == "Australian" and stops[0].day == "16 Mar" and len(stops) == len(CALENDAR_2025)
