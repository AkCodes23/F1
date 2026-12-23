"""The race session with one car per trained model, with a car for the player, and what its timing tower says."""
import numpy as np
import pytest

from f1sim.race.control import GREEN, ControlParams, RaceControl
from f1sim.race.race import Race
from f1sim.viewer.field import Entrant, trained_field
from f1sim.viewer.grand_prix import RaceSession


def coast(obs):
    return np.tile(np.array([0.0, 0.2], dtype=np.float32), (len(obs), 1))


FIELD = (Entrant("FastTD3", coast, 1.0, ("Spielberg",)), Entrant("CrossQ", coast, 0.6, ("Spielberg",)), Entrant("Rules"))


def test_there_is_one_car_for_each_entrant_and_it_bears_its_name():
    session = RaceSession("Spielberg", laps=2, field=FIELD)
    assert [row.name for row in session.tower()] == ["FastTD3", "CrossQ", "Rules"]
    assert session.sim.n_cars == 3 and session.player is None
    assert [p is not None for p in session.drivers.policies] == [True, True, False]


def test_on_a_circuit_where_a_model_never_trained_the_rules_drive_its_car_and_the_name_says_so():
    session = RaceSession("Monza", laps=1, field=FIELD)
    assert session.tower()[0].name == "FastTD3 (rules)"
    assert all(p is None for p in session.drivers.policies)


def test_a_race_of_models_is_not_spent_behind_the_safety_car():
    race = Race("Spielberg", 2, 2)
    control = RaceControl(race, ControlParams(neutralise=False))
    race.place(0, 500.0, 0.0, speed=40.0)
    race.place(1, 900.0, 0.0, speed=40.0)
    for _ in range(int(6 / race.sim.dt)):
        race.step(np.array([[0.0, -1.0], [0.0, 0.3]]))
        control.update()
    assert control.flags.any() and control.state == GREEN


def test_the_player_drives_the_last_car_with_the_keys():
    session = RaceSession("Spielberg", laps=2, field=FIELD, player=True)
    assert session.player == 3 and session.tower()[-1].name == "You"
    for _ in range(20):
        session.step(frozenset())
    assert abs(session.sim.v[3]) < 0.5
    while session.race.t < 0:  # the lights are on
        session.step(frozenset())
    for _ in range(40):
        session.step({"throttle"})
    assert session.sim.v[3] > 10
    session.help_level = "raw"
    session.step(axes=(1.0, -1.0))
    assert session.sim.last_pedal[3] == pytest.approx(-1.0)


def test_a_player_who_hits_the_barrier_or_is_stuck_beside_the_road_is_put_back_on_it():
    session = RaceSession("Spielberg", laps=2, field=FIELD, player=True)
    race, sim, me = session.race, session.sim, session.player
    while race.t < 0:  # the lights are on
        session.step(frozenset())
    race.place(me, 800.0, sim.left[me], speed=20.0)
    to_barrier = sim.left[me] + sim.runoff.barrier[0, sim.near[me], 0]
    back = lambda: abs(sim.lateral[me]) < 1.0 and abs(sim.v[me]) < 0.5 and not race.out[me]
    x, y, heading = sim.tracks[0].pose_at(800.0, to_barrier - 4.0)
    for speed, seconds in ((25.0, 0.5), (5.0, 12.0)):  # hard, and so gently that the car only stands there
        sim.carry(me, x, y, heading + np.pi / 2, speed)
        for step in range(int(seconds / sim.dt)):
            session.step(frozenset())
            if back():
                break
        assert back() and race.distance[me] == pytest.approx(800.0, abs=10.0)


def test_the_player_stops_when_asking_for_it_and_only_then():
    session = RaceSession("Spielberg", laps=3, field=FIELD, player=True)
    race, me, pits = session.race, session.player, session.race.pits
    assert pits.own_call[me] and not pits.own_call[:me].any()
    assert not session.player_called
    session.pit_request()
    assert session.player_called and pits.calls[me] >= 0
    session.pit_request()
    assert not session.player_called
    session.pit_request()
    race.place(me, pits.lane.entry_s - 20.0, 0.0, speed=25.0)
    for _ in range(int(60 / race.sim.dt)):
        session.step({"throttle"} if not pits.inside[me] else frozenset())
        if pits.stops[me]:
            break
    assert pits.stops[me] == 1


def test_lapped_cars_show_laps_and_not_a_misleading_time():
    session = RaceSession("Spielberg", laps=3, field=FIELD)
    session.race.finish_time[:] = [200.0, 215.0, 203.0]
    session.race.flag_laps[:] = [3, 3, 2]
    assert [row.gap for row in session.tower()] == ["200.0 s", "+15.0 s", "+1 lap"]
    assert {row.status for row in session.tower()} == {"finished"}


def test_the_field_of_trained_models_is_one_car_for_each_algorithm_and_the_rules():
    field = trained_field()
    if len(field) < 8:
        pytest.skip("the trained models are not on this computer")
    assert len({entrant.name for entrant in field}) == len(field) == 8
    assert field[-1].policy is None and all(entrant.tracks == ("Spielberg",) for entrant in field[:-1])
    assert field[0].policy(np.zeros((1, 42), dtype=np.float32)).shape == (1, 2)


def test_models_that_trained_in_races_take_the_place_of_the_others(tmp_path, monkeypatch):
    import json
    from f1sim.viewer import field
    monkeypatch.setattr("f1sim.rl.evaluate.load_policy", lambda path: path.parent.name)
    def run(name, car, flying, reference):
        (tmp_path / name).mkdir()
        (tmp_path / name / "best.zip").write_text("")
        lap = {"flying_s": flying, "reference_s": reference}
        manifest = {"tracks": ["Monza"], "car": car, "best": {"laps": [lap, {"flying_s": None, "reference_s": 60.0}]}}
        (tmp_path / name / "manifest.json").write_text(json.dumps(manifest))
    run("realistic_car_ppo", "f1-2025", 66.0, 64.0)
    assert [e.car for e in field.trained_field(tmp_path, extra_roots=())] == ["f1-2025"] * 2
    run("racing_ppo", "f1-2025-calibrated", 80.0, 79.0)
    run("racing_sac", "f1-2025-calibrated", 90.0, 79.0)
    found = field.trained_field(tmp_path, extra_roots=())
    assert [e.name for e in found] == ["PPO", "SAC", "Rules"] and {e.car for e in found} == {"f1-2025-calibrated"}
    assert found[0].pace > found[1].pace


def test_trained_field_scans_extra_roots_dedups_and_falls_back_to_latest(tmp_path, monkeypatch):
    import json
    from f1sim.race import field as race_field

    monkeypatch.setattr("f1sim.rl.evaluate.load_policy", lambda path: f"{path.parent.parent.name}/{path.parent.name}/{path.name}")
    primary = tmp_path / "runs"
    cloud = tmp_path / "cloud"

    def make_run(base, name, zip_name, flying, reference=79.0, include_best=True):
        run_dir = base / name
        run_dir.mkdir(parents=True)
        (run_dir / zip_name).write_text("")
        lap = {"flying_s": flying, "reference_s": reference}
        manifest = {"tracks": ["Spielberg"], "car": "f1-2025-calibrated"}
        if include_best:
            manifest["best"] = {"laps": [lap]}
        else:
            manifest["latest"] = {"laps": [lap]}
        (run_dir / "manifest.json").write_text(json.dumps(manifest))

    make_run(primary, "racing_sac", "best.zip", 82.0)
    make_run(cloud, "racing_sac", "best.zip", 75.0)
    make_run(cloud, "racing_ppo", "latest.zip", 81.0, include_best=False)
    # Missing manifest should be skipped without crashing.
    (cloud / "racing_tqc").mkdir(parents=True)
    (cloud / "racing_tqc" / "best.zip").write_text("")

    found = race_field.trained_field(primary, extra_roots=(cloud,))
    by_name = {e.name: e for e in found}
    assert set(by_name) == {"SAC", "PPO", "Rules"}
    assert by_name["SAC"].policy == "runs/racing_sac/best.zip"
    assert by_name["PPO"].policy == "cloud/racing_ppo/latest.zip"
    assert found[-1].name == "Rules"


def test_mixed_field_fills_16_cars_with_distinct_trained_algorithms(tmp_path, monkeypatch):
    import json
    from f1sim.race import field as race_field

    monkeypatch.setattr("f1sim.rl.evaluate.load_policy", lambda path: path.parent.name)
    for algo, flying in [("fasttd3", 78.0), ("flashsac", 79.0), ("sac", 80.0),
                         ("tqc", 81.0), ("ppo", 82.0), ("apprentice", 83.0)]:
        run_dir = tmp_path / f"racing_{algo}"
        run_dir.mkdir()
        (run_dir / "best.zip").write_text("")
        manifest = {
            "tracks": ["Spielberg"],
            "car": "f1-2025-calibrated",
            "best": {"laps": [{"flying_s": flying, "reference_s": 78.0}]},
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest))

    grid = race_field.mixed_field(16, root=tmp_path, extra_roots=())
    assert len(grid) == 16
    assert len({e.name for e in grid}) == 16
    model_names = {e.name for e in grid if e.policy is not None}
    assert {"FastTD3", "FlashSAC", "SAC", "TQC", "PPO", "Apprentice"} <= model_names
    assert grid[-1].policy is None and grid[-1].name.startswith("Rules")
