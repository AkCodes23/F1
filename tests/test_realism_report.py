"""The realism report on made-up laps, stops and races whose answers are known. No real data and no racing line are needed."""
import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from f1sim.realism import against, cli, lap, power, race_laps, tyres
from f1sim.realism.figures import FAIL, INFO, MISSING, PASS, figure, missing
from f1sim.realism.report import markdown
from f1sim.track.catalog_v2 import CIRCUITS
from f1sim.validate_car import SPEED_BANDS, corner_pairs
from f1sim.validate_corners import usual_line
from f1sim.validate_traces import Trace, seen_like

LENGTH = 3000.0


def told(pairs, limit=5.0, resolution=1.0, **more):
    return figure("corners", "time", "Monza", "s", pairs, limit=limit, resolution=resolution, source="made up", **more)


def lap_through(corners) -> Trace:
    """80 m/s, down to the given speed (m/s) at each place (m) and up again within 150 m."""
    s = np.arange(0.0, LENGTH, 4.0)
    v = np.min([80 - (80 - low) * np.clip(1 - np.abs(s - at) / 150, 0, 1) for at, low in corners], axis=0)
    t = np.concatenate([[0.0], np.cumsum(8.0 / (v[1:] + v[:-1]))])
    zero = np.zeros(len(s))
    return Trace(float(t[-1] + 4 / 80), t, s, v, zero + 100, zero > 1, zero, s, zero, zero, zero, place_error=1.0)


# ------------------------------------------------------------------ one figure

def test_a_corner_too_fast_does_not_hide_one_too_slow():
    f = told([(10.0, 11.0), (10.0, 9.0)])
    assert (f["error"], f["size"], f["verdict"]) == (0.0, 10.0, FAIL)


def test_the_verdict_says_when_the_data_cannot_be_sure():
    assert told([(100.0, 104.5)])["verdict"] == PASS and told([(100.0, 104.5)])["unsure"]
    assert not told([(100.0, 101.0)])["unsure"]
    assert told([(100.0, 150.0)], limit=None)["verdict"] == INFO


@pytest.mark.parametrize("pairs", [[], [(np.nan, 1.0)], [(1.0, np.inf)]])
def test_nothing_to_compare_is_said_and_is_no_pass(pairs):
    f = told(pairs)
    assert f["verdict"] == MISSING and f["real"] is None and f["note"]


# ------------------------------------------------------------------ the ideal lap

def test_corners_are_measured_as_validate_car_does():
    real, ours = lap_through([(700, 25.0), (1500, 45.0), (2300, 65.0)]), lap_through([(700, 28.0), (1500, 44.0), (2300, 66.0)])
    seen = seen_like(ours, real, LENGTH)
    rows, pairs = lap.corner_rows(real, seen, LENGTH), corner_pairs(real, seen, LENGTH)
    assert [r["band"] for r in rows] == ["slow", "medium", "fast"]
    for *_, band in SPEED_BANDS:
        here = [(r["real_kmh"], r["ours_kmh"]) for r in rows if r["band"] == band]
        assert np.allclose(here, pairs[f"slowest km/h, {band} corners"], atol=0.01)
        here = [(r["real_s"], r["ours_s"]) for r in rows if r["band"] == band]
        assert np.allclose(here, pairs[f"seconds, {band} corners"], atol=1e-4)


def test_every_circuit_is_in_a_group_and_only_measured_widths_count_as_measured():
    assert {lap.group_of(c) for c in CIRCUITS} == set(lap.GROUPS)
    assert not lap.has_estimated_widths("Shanghai") and lap.has_estimated_widths("Monaco")
    assert lap.group_of("Monza") == "fit" and lap.group_of("Suzuka") == "check" and lap.group_of("SaoPaulo") == "other"


def test_a_missing_real_lap_is_named(monkeypatch, tmp_path):
    monkeypatch.setattr(lap, "REFERENCE", tmp_path)
    done = lap.measure_circuit("Monza")
    assert done["figures"][0]["verdict"] == MISSING and "fetch_real_laps" in done["figures"][0]["note"]
    assert lap.over_groups([done]) == []


def test_the_corrected_car_is_judged_on_its_fastest_line_and_the_others_on_the_line_they_were_fitted_on():
    assert usual_line("f1-2025-calibrated") == "fastest" and usual_line("f1-2025") == "curvature"


# ------------------------------------------------------------------ power, tyres

def test_power_is_sorted_by_how_long_the_throttle_was_open():
    rows = np.array([(1.0, 600.0), (2.0, 610.0), (3.0, 620.0), (9.0, 580.0), (9.05, 525.0), (12.0, 535.0)])
    found = power.by_span(rows)
    assert found["0 to 2 s"].tolist() == [600.0, 610.0] and found["over 9 s"].tolist() == [525.0, 535.0]
    end = power.end_figure("Monza", found)
    assert end["ours"] == 530.0 and end["error"] == -6.0  # from the nearer end of 536 to 574


def test_power_over_groups_and_circuits_without_a_long_straight():
    short = power.by_span(np.array([(1.0, 600.0)]))
    assert power.end_figure("Monaco", short)["verdict"] == MISSING and power.end_figure("Monaco", None)["verdict"] == MISSING
    found = {f["id"]: f for f in power.group_figures({"Monza": short, "Monaco": short})}
    assert found["power/fit/power, 0 to 2 s"]["error"] == 10.0
    assert found["power/check/power, 0 to 2 s"]["verdict"] == MISSING


def test_tyre_loss_passes_within_the_range_over_all_ways_to_measure_it():
    inside, outside = tyres.loss_figures("Monza", {"C4": 0.05, "C3": 0.06})
    assert inside["verdict"] == PASS and outside["verdict"] == FAIL
    assert tyres.loss_overall([inside, outside])[0]["events"] == 2 and tyres.loss_overall([]) == []


def test_a_tyre_that_outlasts_the_longest_real_stint_is_no_miss():
    row = lambda compound, life: tyres.Row("Monza", compound, 80.0, 0.05, life, 100, 100, 1.0, 1.0)
    found = {f["what"][-2:]: f for f in tyres.row_figures("Monza", [row("C3", 70), row("C4", 40), row("C5", 9)]) if "stint" in f["what"]}
    assert found["C3"]["verdict"] == PASS and found["C4"]["error"] == -6.0 and found["C4"]["verdict"] == FAIL


# ------------------------------------------------------------------ races

def made_up_race(folder, circuit="Monza", laps=12, rain=0):
    """Three cars, 1 s apart. Car 2 passes car 1 on lap 5 and car 3 passes both by staying out; laps 8 and 9 behind the safety car."""
    start, at, rows = datetime(2025, 1, 1), {1: 0.0, 2: 1.0, 3: 20.0}, []
    for number in range(1, laps + 1):
        for car in at:
            took = 90.0 + 50 * (number in (8, 9)) - 2 * (car == 2 and number == 5) + 25 * (car != 3 and number == 11)
            rows.append({"driver_number": car, "lap_number": number, "lap_duration": took, "date_start": (start + timedelta(seconds=at[car])).isoformat()})
            at[car] += took
    (folder / circuit).mkdir(parents=True)
    book = {"laps": rows, "pits": [{"driver_number": c, "lap_number": 11} for c in (1, 2)], "weather": [{"rainfall": rain}], "stints": []}
    (folder / circuit / "race.json").write_text(json.dumps(book))


def test_only_places_won_on_the_road_count_and_safety_cars_are_found(tmp_path):
    made_up_race(tmp_path)
    race = race_laps.real_race("Monza", tmp_path)
    won, driven = race_laps.overtakes(race)
    assert won == 1 and driven > 10
    seconds, periods = race_laps.safety_car_laps(race)
    assert seconds.tolist() == [140.0, 140.0] and periods == [2]


def test_wet_and_missing_races_are_left_out(tmp_path):
    made_up_race(tmp_path, rain=1)
    assert race_laps.real_race("Monza", tmp_path) is None and race_laps.real_race("Spa", tmp_path) is None
    assert all(f["verdict"] == MISSING and f["note"] for f in race_laps.race_figures(["Monza", "Spa"], None, tmp_path))


def test_a_simulated_race_is_read_the_same_way(tmp_path):
    made_up_race(tmp_path / "books")
    real = race_laps.real_race("Monza", tmp_path / "books")
    rows, stops = [{"kind": "start", "track": "Monza"}], {0: 0, 1: 0, 2: 0}
    for n in range(12):
        for car in range(3):
            stops[car] += car != 2 and n == 10
            rows.append({"kind": "lap", "car": car, "lap": n + 1, "t": real.at[n, car] + real.seconds[n, car], "last": real.seconds[n, car], "stops": stops[car]})
    (tmp_path / "Monza_1_12.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    circuit, ours = race_laps.our_race(tmp_path / "Monza_1_12.jsonl")
    assert circuit == "Monza" and race_laps.overtakes(ours)[0] == 1
    assert race_laps.safety_car_laps(ours)[1] == [2]
    (tmp_path / "other.jsonl").write_text('{"kind": "msg"}\n')
    with pytest.raises(ValueError, match="race_event_log"):
        race_laps.our_race(tmp_path / "other.jsonl")


# ------------------------------------------------------------------ the whole report

def report_of(*figures):
    circuits = [{"circuit": "Monza", "group": "fit", "used_for_fitting": True, "estimated_widths": False, "corners": []}]
    return {"version": cli.VERSION, "car": lap.CAR, "made": "now", "code": "x", "quick": True, "circuits": circuits, "figures": list(figures)}


def test_against_names_what_got_better_worse_and_lost():
    before = report_of(told([(100.0, 110.0)]), figure("lap", "a", "Monza", "s", [(100, 101)], limit=3, resolution=1, source=""),
                       figure("lap", "b", "Monza", "s", [(100, 101)], limit=3, resolution=1, source=""))
    now = report_of(told([(100.0, 102.0)]), figure("lap", "a", "Monza", "s", [(100, 104)], limit=3, resolution=1, source=""),
                    missing("lap", "b", "Monza", "s", "gone"))
    found = against.compare(before, now)
    assert {c["id"]: c["kind"] for c in found["changed"]} == {"corners/Monza/time": "better", "lap/Monza/a": "WORSE"}
    assert found["no_longer_measured"] == ["lap/Monza/b"]
    assert "FAIL -> pass" in against.as_text(found)
    several = report_of(told([(100.0, 110.0)]) | {"over": ["Monza"]}), report_of(told([(100.0, 120.0)]) | {"over": ["Monza", "Spa"]})
    assert against.compare(*several)["over_other_circuits"] and not against.compare(*several)["changed"]
    assert not against.compare(now, now)["changed"] and not against.compare(now, now)["no_longer_measured"]


def fake_circuit(circuit, lines):
    pairs = {"ideal lap": dict(section="lap", what="ideal lap", unit="s", pairs=[(80.0, 79.0)], limit=3.0, resolution=0.5, source="made up")}
    return {"circuit": circuit, "group": lap.group_of(circuit), "why": None, "pairs": pairs, "corners": [], "figures": [
        figure(where=circuit, **t) for t in pairs.values()]}


def test_the_command_writes_the_same_twice_and_compares(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "measure_circuit", fake_circuit)
    run = lambda name, *more: cli.main(["--quick", "--circuits", "Spa", "Monza", "--out", str(tmp_path / name), *more])
    run("a"), run("b", "--against", str(tmp_path / "a" / "realism.json"))
    a, b = (json.loads((tmp_path / name / "realism.json").read_text()) for name in "ab")
    assert a["figures"] == b["figures"] and [c["circuit"] for c in a["circuits"]] == ["Monza", "Spa"]
    assert b["against"]["changed"] == [] and "2 pass, 0 fail" in capsys.readouterr().out
    assert "| Monza | fit | measured | 80.00 | 79.00 | -1.2% | 3% | pass |" in (tmp_path / "a" / "realism.md").read_text()


@pytest.mark.parametrize("words", [["--circuits", "Atlantis"], ["--jobs", "0"], ["--against", "nowhere.json"], ["--races", "nowhere"]])
def test_wrong_words_are_explained(words, capsys):
    with pytest.raises(SystemExit):
        cli.parse(words)
    assert "error:" in capsys.readouterr().err


def test_a_report_without_any_data_can_be_written():
    text = markdown(report_of(missing("lap", "ideal lap", "Monza", "s", "no real lap here")))
    known = markdown(report_of(missing("race", "overtakes", "Monza", "", "no simulated race") | {"real": 3.06}))
    assert "| overtakes | Monza | 3.06" in known and "no simulated race" in known
    assert "no real lap here" in text and "1 without data" in text
