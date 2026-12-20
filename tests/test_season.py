"""The season: calendar, results, standings after each round, and the file it lives in. No simulator."""
import json
import os

import pytest

from f1sim.race.points import RaceResult
from f1sim.race.season import CALENDAR_2025, Entry, RoundResult, Season, SeasonFileError, load, save

ENTRIES = (Entry("Ada", "Red"), Entry("Bo", "Red"), Entry("Cy", "Blue"), Entry("Di", "Blue"))


SIXTEEN = tuple(r for r in CALENDAR_2025 if r.number not in (2, 6, 7, 15, 20, 21, 23))  # no sprint in the second round


def new_season(**changes) -> Season:
    return Season(**({"year": 2025, "laps": 5, "seed": 3, "entries": ENTRIES, "calendar": SIXTEEN} | changes))


def result(order, sprint=False, laps=5, **details) -> RaceResult:
    return RaceResult(tuple(order), (laps,) * len(order), laps, sprint=sprint, **details)


def play(season, order, sprint_order=None) -> Season:
    sprint = result(sprint_order or order, True, 2) if season.next_round.sprint else None
    return season.record(RoundResult(season.next_round.number, tuple(order), result(order), sprint))


def test_the_calendar_has_all_circuits_in_the_order_of_2025():
    assert [r.track for r in CALENDAR_2025] == [
        "Melbourne", "Shanghai", "Suzuka", "Sakhir", "Jeddah", "Miami", "Imola", "Monaco", "Catalunya", "Montreal", "Spielberg",
        "Silverstone", "Spa", "Budapest", "Zandvoort", "Monza", "Baku", "Singapore", "Austin", "MexicoCity", "SaoPaulo",
        "Lusail", "YasMarina"]
    assert [r.number for r in CALENDAR_2025] == [*range(1, 22), 23, 24]  # Las Vegas waits for a better road
    assert [r.track for r in CALENDAR_2025 if r.sprint] == ["Shanghai", "Miami", "Spa", "Austin", "SaoPaulo", "Lusail"]
    assert [r.date for r in CALENDAR_2025] == sorted(r.date for r in CALENDAR_2025)


def test_every_round_is_on_a_circuit_that_exists():
    from f1sim.track.catalog_v2 import CIRCUITS
    assert {r.track for r in CALENDAR_2025} == set(CIRCUITS)


def test_standings_can_be_asked_for_after_any_round():
    season = play(play(new_season(), (0, 1, 2, 3)), (2, 3, 1, 0))
    assert [(s.name, s.points) for s in season.drivers(1)] == [(0, 25), (1, 18), (2, 15), (3, 12)]
    assert [(s.name, s.points) for s in season.drivers()] == [(2, 40), (0, 37), (1, 33), (3, 30)]
    assert [(s.name, s.points) for s in season.constructors(1)] == [("Red", 43), ("Blue", 27)]
    assert {(s.name, s.points, s.position) for s in season.constructors()} == {("Red", 70, 1), ("Blue", 70, 1)}  # a full tie
    with pytest.raises(ValueError, match="rounds"):
        season.drivers(3)


def test_sprint_points_count_but_sprint_wins_do_not():
    season = new_season()
    while not season.next_round.sprint:
        season = play(season, (0, 1, 2, 3))
    before = {s.name: s.points for s in season.drivers()}
    after = {s.name: s for s in play(season, (0, 1, 2, 3), (3, 2, 1, 0)).drivers()}
    assert after[3].points - before[3] == 12 + 8
    assert after[3].places == (0, 0, 0, 10)


def test_recording_a_round_leaves_the_old_season_alone_and_the_season_ends():
    season = new_season()
    first = play(season, (0, 1, 2, 3))
    assert season.rounds == () and len(first.rounds) == 1 and first.next_round.track == "Suzuka"
    while season.next_round:
        season = play(season, (0, 1, 2, 3))
    assert len(season.rounds) == 16
    with pytest.raises(ValueError, match="over"):
        season.record(first.rounds[0])


@pytest.mark.parametrize("wrong", [
    RoundResult(3, (0, 1, 2, 3), result((0, 1, 2, 3))),                               # not the next round
    RoundResult(1, (0, 1, 2, 3), result((0, 1, 2, 3)), result((0, 1, 2, 3), True)),    # no sprint there
    RoundResult(1, (0, 1, 2, 3), result((0, 1, 2, 7))),                               # unknown car
    RoundResult(1, (0, 1, 2, 2), result((0, 1, 2, 3))),                               # twice in qualifying
    RoundResult(1, (0, 1, 2, 3), result((0, 1, 2, 3), True)),                         # a sprint as the race
])
def test_a_result_that_does_not_fit_is_refused(wrong):
    with pytest.raises(ValueError):
        new_season().record(wrong)


@pytest.mark.parametrize("changes", [
    {"laps": 0}, {"year": 1999}, {"entries": ENTRIES[:1]}, {"entries": ENTRIES[:1] * 2}, {"calendar": ()},
    {"calendar": CALENDAR_2025[::-1]}])
def test_an_impossible_season_is_refused(changes):
    with pytest.raises(ValueError):
        new_season(**changes)


def test_a_season_comes_back_from_its_file_as_it_was(tmp_path):
    season = play(new_season(), (0, 1, 2, 3))
    special = RaceResult((1, 0, 3, 2), (5, 5, 5, 4), 5, green_laps=3, stopped=True, fastest_lap=3,
                         disqualified=frozenset({2}), tied=((1, 0),))
    season = season.record(RoundResult(3, (3, 2, 1, 0), special))
    while len(season.rounds) < 10:  # up to and with a sprint
        season = play(season, (0, 1, 2, 3))
    file = tmp_path / "seasons" / "one.json"
    save(season, file)
    assert load(file) == season
    assert play(load(file), (3, 2, 1, 0)).drivers() == play(season, (3, 2, 1, 0)).drivers()


def test_a_save_that_fails_leaves_the_old_file_whole(tmp_path, monkeypatch):
    file = tmp_path / "one.json"
    save(new_season(), file)

    def broken(*_):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError):
        save(play(new_season(), (0, 1, 2, 3)), file)
    assert load(file) == new_season()
    assert [p.name for p in tmp_path.iterdir()] == ["one.json"]


def edit_version(d): d["version"] = 99
def edit_key(d): del d["seed"]
def edit_extra(d): d["note"] = "?"
def edit_car(d): d["rounds"][0]["race"]["order"] = ["0", "1", "2", "3"]
def edit_flag(d): d["calendar"][0]["sprint"] = "no"
def edit_laps(d): d["rounds"][0]["race"]["laps"][0] = 6
def edit_round(d): d["rounds"][0]["number"] = 4
def edit_name(d): d["entries"][0]["name"] = None
def edit_bool(d): d["laps"] = True
def edit_tied(d): d["rounds"][0]["race"]["tied"] = [[]]
def edit_fastest(d): d["rounds"][0]["race"]["fastest_lap"] = 99
def edit_banned(d): d["rounds"][0]["race"]["disqualified"] = [99]
def edit_green(d): d["rounds"][0]["race"]["green_laps"] = -5
def edit_track(d): d["calendar"][5]["track"] = "Atlantis"


@pytest.mark.parametrize("edit", [edit_version, edit_key, edit_extra, edit_car, edit_flag, edit_laps, edit_round,
                                  edit_name, edit_bool, edit_tied, edit_fastest, edit_banned, edit_green, edit_track])
def test_a_file_that_was_tampered_with_is_refused(tmp_path, edit):
    file = tmp_path / "one.json"
    save(play(new_season(), (0, 1, 2, 3)), file)
    data = json.loads(file.read_text(encoding="utf-8"))
    edit(data)
    file.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SeasonFileError, match="one.json"):
        load(file)


@pytest.mark.parametrize("text", ["", "{", "[]", "null"])
def test_half_a_file_is_refused(tmp_path, text):
    file = tmp_path / "one.json"
    file.write_text(text)
    with pytest.raises(SeasonFileError):
        load(file)
