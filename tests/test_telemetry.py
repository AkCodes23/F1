"""Telemetry must agree with the simulation and never invent a channel."""
import csv
import json

import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.drivers import CentrelineDriver
from f1sim.sim.telemetry import GRAVITY, Telemetry, channels


def drive(track="Spielberg", laps=2, s=0.0, speed=0.0):
    """Scripted laps. Returns the sim, its telemetry and the lap times the sim itself reported."""
    sim = BatchSim([track], 1)
    sim.place(0, s=s, speed=speed)
    driver, telemetry, reported = CentrelineDriver(sim), Telemetry(sim), []
    while sim.laps[0] < laps and sim.t[0] < 400:
        sim.step(driver.act())
        telemetry.record()
        if sim.laps[0] > len(reported):
            reported.append(float(sim.last_lap[0]))
    return sim, telemetry, reported


@pytest.fixture(scope="module")
def run():
    return drive(laps=3)


def test_lap_times_match_the_simulation_and_sectors_add_up(run):
    _, telemetry, reported = run
    laps = telemetry.laps(0)
    assert [lap.time for lap in laps] == pytest.approx(reported, abs=1e-6)
    for lap in laps:
        assert len(lap.sectors) == 3 and sum(lap.sectors) == pytest.approx(lap.time)
    assert [lap.standing for lap in laps] == [True, False, False]


def test_best_lap_ignores_the_standing_start(run):
    _, telemetry, reported = run
    assert telemetry.best_lap(0) == pytest.approx(min(reported[1:]))


def test_a_mid_lap_spawn_gives_a_flying_first_lap_and_no_partial_one():
    _, telemetry, reported = drive(laps=1, s=1500, speed=20)
    (lap,) = telemetry.laps(0)
    assert not lap.standing and lap.time == pytest.approx(reported[0], abs=1e-6)


def test_g_forces_agree_with_the_motion(run):
    sim, telemetry, _ = run
    log = telemetry.table(0)
    speed = log["speed"] / 3.6
    gained = np.diff(speed)
    assert gained == pytest.approx(log["long_g"][1:] * GRAVITY * sim.dt, abs=1e-3)
    assert np.abs(log["lat_g"][1:]).max() < sim.car.grip_max / GRAVITY * 1.02
    right_turns = sim.tracks[0].curvature < 0
    assert right_turns.mean() > 0.5 and np.nanmean(log["lat_g"]) < 0  # left is positive


def test_pedals_never_overlap_and_grip_is_a_share(run):
    _, telemetry, _ = run
    log = telemetry.table(0)
    assert (log["throttle"] * log["brake"] == 0).all() and log["throttle"].max() == 100 and log["brake"].max() > 20
    assert 0 <= log["grip_used"].min() and log["grip_used"].max() <= 100.01


def test_delta_compares_with_the_best_flying_lap_at_the_same_place(run):
    _, telemetry, _ = run
    log = telemetry.table(0)
    assert np.isnan(log["delta"][log["lap"] <= 2]).all()
    third = log["delta"][log["lap"] == 3]
    assert np.abs(third).max() < 0.2  # the scripted driver repeats itself


def test_delta_last_compares_with_the_lap_before_even_when_that_was_not_the_best():
    _, telemetry, _ = drive(laps=2)
    best = telemetry._reference[0]
    telemetry._last[0] = np.array([best[0], best[1] + 1.0])  # as if the lap before had been a second slower
    _, _, _, to_best, to_last = telemetry._lap_state(0, 2 * telemetry._length(0) + 500.0)
    assert to_last == pytest.approx(to_best - 1.0)


def test_delta_last_is_empty_after_the_standing_lap_and_known_after_a_flying_one(run):
    log = run[1].table(0)
    assert np.isnan(log["delta_last"][log["lap"] <= 2]).all()
    third = log["lap"] == 3
    assert log["delta_last"][third] == pytest.approx(log["delta"][third])  # the lap before was the only flying one


def test_leaving_the_track_is_an_event_and_credits_no_lap():
    sim = BatchSim(["Monza"], 2)
    for c in range(2):
        sim.place(c, s=100, speed=60)
    telemetry = Telemetry(sim)
    for _ in range(60):
        sim.step(np.array([[1.0, 0.0], [0.0, 0.0]]))
        telemetry.record()
    assert [(e["car"], e["event"]) for e in telemetry.events if e["event"] == "off track"] == [(0, "off track")]
    assert telemetry.laps(0) == []


def test_a_respawn_starts_a_new_stint_without_a_false_g_spike():
    sim = BatchSim(["Monza"], 1)
    telemetry = Telemetry(sim)
    sim.place(0, s=100, speed=80)
    for _ in range(10):
        sim.step(np.zeros((1, 2))); telemetry.record()
    sim.place(0, s=3000, speed=0)
    for _ in range(10):
        sim.step(np.zeros((1, 2))); telemetry.record()
    log = telemetry.table(0)
    assert set(log["stint"]) == {1, 2} and np.nanmin(log["long_g"]) > -3


def test_channels_the_car_model_lacks_are_declared_but_never_given_a_value(run):
    sim, telemetry, _ = run
    missing = {ch.name for ch in channels(sim.car) if not ch.modelled}
    assert {"tyre_temp_fl", "tyre_wear_rr", "brake_temp_fl", "ers_charge", "fuel_mass", "downforce"} <= missing
    assert missing.isdisjoint(telemetry.table(0)) and missing.isdisjoint(telemetry.latest(0))


def test_logs_are_written_while_driving(tmp_path):
    sim = BatchSim(["Spielberg"], 1)
    telemetry = Telemetry(sim, folder=tmp_path, labels=["You"])
    for _ in range(40):
        sim.step(np.array([[0.0, 1.0]])); telemetry.record()
    telemetry.close()
    rows = list(csv.DictReader(open(tmp_path / "car1.csv")))
    assert len(rows) == 40 and float(rows[-1]["speed"]) == pytest.approx(sim.v[0] * 3.6, abs=0.01)
    about = json.loads((tmp_path / "channels.json").read_text())
    assert about["cars"] == ["You"] and about["channels"]["speed"]["unit"] == "km/h"
    assert "tyre_temp_fl" in about["not_modelled"]


def test_history_is_bounded_when_asked():
    sim = BatchSim(["Spielberg"], 1)
    telemetry = Telemetry(sim, keep=25)
    for _ in range(80):
        sim.step(np.array([[0.0, 1.0]])); telemetry.record()
    assert len(telemetry.table(0)["speed"]) == 25


def test_a_lap_finished_by_crashing_over_the_line_does_not_count():
    sim = BatchSim(["Spielberg"], 1)
    t = sim.tracks[0]
    sim.place(0, s=t.length - 1, speed=60)
    sim.start[0], sim.travelled[0] = 0.0, t.length - 1  # as if one whole lap had been driven
    sim.x[0], sim.y[0], _ = t.pose_at(t.length - 1, t.w_left[-1] - 0.02)
    sim.heading[0] += 0.3
    sim.step(np.zeros((1, 2)))
    assert sim.off[0] and sim.laps[0] == 0


def test_lap_events_serialize_cleanly_to_jsonl(tmp_path):
    import json

    from f1sim.viewer.grand_prix import RaceSession

    session = RaceSession("Spielberg", cars=1, laps=2, seed=0, log=tmp_path)
    for _ in range(int(180.0 / session.sim.dt)):
        session.step()
        if session.telemetry.laps(0):
            break
    session.telemetry.close()
    assert session.telemetry.laps(0)
    lines = (tmp_path / "events.jsonl").read_text().strip().splitlines()
    parsed = [json.loads(line) for line in lines]
    lap_events = [e for e in parsed if e["event"] == "lap"]
    assert lap_events and isinstance(lap_events[0]["standing"], bool)
