"""The race viewer's session with race control: flags, safety car and penalties reach drivers, standings and telemetry."""
import sys

from f1sim.race.control import GREEN
from f1sim.race.full_race import full_race
from f1sim.race.models import ModelDrivers
from f1sim.sim.cooling import Cooling
from f1sim.sim.wheels import Wheels
from f1sim.viewer import grand_prix, launch
from f1sim.viewer.field import Entrant
from f1sim.viewer.grand_prix import RaceSession
from f1sim.viewer.pages import pages


def test_a_wreck_on_the_road_brings_out_race_control_in_the_session():
    session = RaceSession("Monza", cars=6, laps=2)
    for _ in range(200):
        session.step()
    session.race.out[2] = True
    for _ in range(400):
        session.step()
    assert session.control.state != GREEN and session.control.flags.any()
    assert any("SAFETY CAR" in text for _, text in session.control.messages)
    assert session.telemetry.latest(0)["race_control"] == session.control.state
    assert session.message() == session.control.messages[-1][1]


def test_the_standings_count_a_time_penalty_at_the_flag():
    session = RaceSession("Monza", cars=3, laps=1)
    session.race.finish_time[:] = [80.0, 81.0, 90.0]
    session.race.flag_laps[:] = 1
    session.control.give(0, "5 s", "speeding")
    assert [c for c, _ in session.standings()] == [1, 0, 2]


def test_the_session_shows_a_page_for_race_control_and_one_for_damage():
    session = RaceSession("Monza", cars=2, laps=1)
    assert {"Race control", "Damage"} <= {page.title for page in pages(session.telemetry.channels)}


def test_default_race_session_uses_16_cars_with_realism_flags_off():
    session = RaceSession("Spielberg")
    wheels = next(e for e in session.sim.effects if isinstance(e, Wheels))
    cooling = next(e for e in session.sim.effects if isinstance(e, Cooling))
    assert session.sim.n_cars == 16
    assert session.race.wake_shift > 0
    assert wheels.params.split_yaw is False
    assert cooling.params.dirty_air_temp == 0.0


def test_race_session_opt_in_realism_flags_keep_full_race_defaults():
    session = RaceSession("Spielberg", cars=2, laps=1, split_yaw=True, dirty_air_heating=True)
    wheels = next(e for e in session.sim.effects if isinstance(e, Wheels))
    cooling = next(e for e in session.sim.effects if isinstance(e, Cooling))
    assert wheels.params.split_yaw is True
    assert cooling.params.dirty_air_temp == 35.0
    session.step()
    session.restart()
    wheels_after = next(e for e in session.sim.effects if isinstance(e, Wheels))
    cooling_after = next(e for e in session.sim.effects if isinstance(e, Cooling))
    assert wheels_after.params.split_yaw is True
    assert cooling_after.params.dirty_air_temp == 35.0
    base = full_race("Spielberg", cars=2, laps=1)
    assert next(e for e in base.sim.effects if isinstance(e, Wheels)).params.split_yaw is False
    assert next(e for e in base.sim.effects if isinstance(e, Cooling)).params.dirty_air_temp == 0.0


def test_cli_forwards_split_yaw_and_dirty_air_heating(monkeypatch):
    seen = {}

    def fake_run(args, session, title, hint):
        seen["session"] = session

    monkeypatch.setattr(launch, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [
        "grand_prix", "--track", "Spielberg", "--cars", "2", "--laps", "1",
        "--split-yaw", "--dirty-air-heating",
    ])
    grand_prix.main()
    session = seen["session"]
    assert next(e for e in session.sim.effects if isinstance(e, Wheels)).params.split_yaw is True
    assert next(e for e in session.sim.effects if isinstance(e, Cooling)).params.dirty_air_temp == 35.0


def test_large_model_field_enables_race_control_neutralisation():
    eight = tuple(Entrant(f"Model {k}") for k in range(1, 9))
    small = eight[:4]
    assert RaceSession("Spielberg", laps=1, field=eight).control.params.neutralise is True
    assert RaceSession("Spielberg", laps=1, field=small).control.params.neutralise is False


def test_cli_mixed_and_aggressive_forwarding(monkeypatch, capsys):
    seen = {"calls": []}
    sample_grid = tuple(Entrant(f"Algo{k}", car="f1-2025-calibrated") for k in range(1, 17))

    def fake_run(args, session, title, hint):
        seen["session"] = session

    def fake_drivers(race, control, policies, **kwargs):
        seen["calls"].append(kwargs)
        filtered = {k: v for k, v in kwargs.items() if k != "aggressive"}
        return ModelDrivers(race, control, policies, **filtered)

    monkeypatch.setattr(launch, "run", fake_run)
    monkeypatch.setattr(grand_prix, "ModelDrivers", fake_drivers)
    monkeypatch.setattr(grand_prix, "mixed_field", lambda cars=16: sample_grid[:cars])
    monkeypatch.setattr(sys, "argv", [
        "grand_prix", "--track", "Spielberg", "--laps", "1", "--mixed", "--aggressive",
    ])
    grand_prix.main()
    session = seen["session"]
    out = capsys.readouterr().out
    assert session.sim.n_cars == 16
    assert session.control.params.neutralise is True
    assert session.aggressive is True
    assert seen["calls"][0].get("aggressive") is True
    assert "Algo1" in out and "Algo16" in out
    session.step()
    session.restart()
    assert seen["calls"][-1].get("aggressive") is True
