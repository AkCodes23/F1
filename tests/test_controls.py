"""Changing circuit and playback speed while a session runs. No graphics."""
import json

import numpy as np
import pytest

from f1sim.viewer.session import HumanSession, LiveSession, Playback, WatchSession


def coast(obs):
    return np.tile([0.0, 0.5], (len(obs), 1))


def test_every_session_can_move_to_another_circuit(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "latest.zip").touch()
    (run / "progress.jsonl").write_text(json.dumps({"minutes": 1, "crash_rate": 1.0}) + "\n")
    live = LiveSession("Monza", [run], lambda path: coast)
    live.refresh()
    for session in (HumanSession("Monza", rivals=[("AI", coast)]), WatchSession("Monza", [("AI", coast)]), live):
        labels = list(session.labels)
        session.step(set()) if isinstance(session, HumanSession) else session.step()
        session.change_track("Spa")
        assert session.sim.names == ["Spa"] and session.labels == labels
        assert session.telemetry.sim is session.sim and (session.sim.t == 0).all()
        for _ in range(40):
            session.step(set()) if isinstance(session, HumanSession) else session.step()
        assert session.sim.v[-1] > 1  # the AI is still driving
        assert session.telemetry.latest(0)
    assert live.curves[0]


def test_moving_keeps_the_fuel_and_tyres_chosen():
    session = HumanSession("Monza", "f1-2025", setup={"fuel": 20, "compound": "soft"})
    session.change_track("Monaco")
    assert session.sim.condition.state.fuel[0] == 20 and session.sim.condition.state.compound[0] == 0


def test_an_unknown_circuit_leaves_the_session_as_it_was():
    session = HumanSession("Monza")
    with pytest.raises(KeyError):
        session.change_track("Atlantis")
    assert session.sim.names == ["Monza"]


def test_logs_of_each_circuit_are_kept(tmp_path):
    session = HumanSession("Monza", log=tmp_path)
    session.step({"throttle"})
    session.change_track("Spa")
    session.step({"throttle"})
    session.telemetry.close()
    assert len(list(tmp_path.rglob("*.csv"))) == 2


def test_playback_runs_faster_and_slower():
    play = Playback(0.05)
    assert play.rate == 1 and play.due(0.1) == 2
    for _ in range(20):
        play.faster()
    assert play.rate == 16 and play.due(0.05) == 16
    for _ in range(20):
        play.slower()
    assert play.rate == 0.25 and play.due(0.05) == 0 and play.blend == pytest.approx(0.25)


def test_playback_skips_time_after_a_stall():
    play = Playback(0.05)
    assert play.due(30.0) == 5


def test_playback_reports_the_speed_it_reaches():
    play = Playback(0.05)
    play.faster()
    for _ in range(100):
        play.due(0.1)
        play.done(steps=2, dt=0.1)  # only half of what was asked
    assert play.reached == pytest.approx(1.0, abs=0.05)
