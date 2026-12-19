"""Driving and watching logic, without opening a window."""
import numpy as np

from f1sim.sim.batch import BatchSim
from f1sim.sim.drivers import CentrelineDriver
from f1sim.viewer.car_mesh import build_car_mesh
from f1sim.viewer.session import HumanSession, KeyboardControl, WatchSession, pick_checkpoints


def test_a_lap_can_be_driven_with_on_off_keys_only():
    session = HumanSession("Spielberg")
    driver = CentrelineDriver(session.sim)
    for _ in range(20 * 200):
        steer, pedal = driver.act()[0]
        now = session.keys.steer
        keys = {"left"} if steer > now + 0.05 else {"right"} if steer < now - 0.05 else set()
        keys |= {"throttle"} if pedal > 0.05 else {"brake"} if pedal < -0.05 else set()
        session.step(keys)
        if session.sim.laps[0]:
            break
    assert session.sim.laps[0] == 1 and session.resets == 0
    (lap,) = session.telemetry.laps(0)
    assert lap.standing and 70 < lap.time < 120
    assert session.best_lap is None  # a standing lap is not comparable with a flying one


def test_steering_keys_ramp_and_recentre():
    k = KeyboardControl()
    first = k.update({"left"}, 0.05)[0]
    for _ in range(20):
        k.update({"left"}, 0.05)
    assert 0 < first < 1 and k.steer == 1
    for _ in range(20):
        k.update(set(), 0.05)
    assert k.steer == 0


def test_human_going_off_is_put_back_on_track_and_loses_the_lap():
    session = HumanSession("Monza")
    for _ in range(20 * 30):
        session.step({"left", "throttle"})
        if session.resets:
            break
    assert session.resets == 1 and not session.sim.off[0] and session.sim.v[0] == 0
    assert session.best_lap is None


def test_watch_session_restarts_once_every_car_is_out():
    crash = lambda obs: np.tile([1.0, 1.0], (len(obs), 1))
    session = WatchSession("Monza", [("a", crash), ("b", crash)])
    for _ in range(20 * 60):
        session.step()
        if session.round > 1:
            break
    assert session.round == 2 and not session.sim.off.any()


def test_checkpoints_span_training_and_end_with_the_best(tmp_path):
    for steps in (64, 100_000, 400_000, 900_000, 1_500_000, 2_000_000):
        (tmp_path / f"step_{steps:09d}.zip").touch()
    (tmp_path / "best.zip").touch()
    picked = pick_checkpoints(tmp_path, 4)
    assert len(picked) == 4 and picked[-1][1].name == "best.zip"
    assert picked[0][1].name == "step_000100000.zip"  # the untrained network is skipped


def test_car_mesh_has_f1_proportions():
    m = build_car_mesh((1, 0, 0), length=5.6, width=2.0)
    size = m.vertices.max(axis=0) - m.vertices.min(axis=0)
    assert abs(size[0] - 2.0) < 0.05 and abs(size[2] - 5.6) < 0.05 and 0.8 < size[1] < 1.3
    assert m.vertices[:, 1].min() >= -1e-6 and m.triangles.max() < len(m.vertices)


def _fake_run(folder, steps, laps=0.5):
    import json
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({"tracks": ["Monza"], "car": "f1"}))
    with open(folder / "progress.jsonl", "a") as log:
        log.write(json.dumps({"minutes": steps / 1e6, "steps": steps, "crash_rate": 0.4, "laps": [
            {"track": "Monza", "clean": False, "flying_s": None, "distance_laps": laps}]}) + "\n")
    (folder / "latest.zip").write_text(str(steps))


def test_live_session_picks_up_new_checkpoints_and_survives_a_half_written_one(tmp_path):
    from f1sim.viewer.session import LiveSession
    loaded = []

    def loader(path):
        text = path.read_text()
        if text == "partial":
            raise ValueError("bad zip")
        loaded.append(int(text))
        return lambda obs: np.zeros((len(obs), 2))

    run = tmp_path / "ppo_a"
    _fake_run(run, 1000)
    session = LiveSession("Monza", [run], loader)
    session.refresh()
    assert loaded == [1000] and "1k steps" in session.labels[0]
    (run / "latest.zip").write_text("partial")
    session.refresh()
    assert loaded == [1000]
    _fake_run(run, 2000)
    session.refresh()
    assert loaded == [1000, 2000] and len(session.curves[0]) == 2


def test_live_session_restarts_each_crashed_car_on_its_own(tmp_path):
    from f1sim.viewer.session import LiveSession
    for name in ("ppo_a", "ppo_b"):
        _fake_run(tmp_path / name, 1000)
    crash, coast = lambda o: np.tile([1.0, 1.0], (len(o), 1)), lambda o: np.tile([0.0, 0.1], (len(o), 1))
    session = LiveSession("Monza", [tmp_path / "ppo_a", tmp_path / "ppo_b"],
                          lambda p: crash if "ppo_a" in str(p) else coast)
    session.refresh()
    for _ in range(20 * 15):
        session.step()
    assert session.crashes[0] >= 1 and session.crashes[1] == 0
    assert session.sim.t[1] > session.sim.t[0]


def test_live_session_does_not_credit_a_new_version_with_the_old_ones_laps(tmp_path):
    from f1sim.viewer.session import LiveSession
    run = tmp_path / "ppo_a"
    _fake_run(run, 1000)
    holder = {}
    scripted = lambda obs: holder["driver"].act()
    session = LiveSession("Spielberg", [run], lambda p: scripted)
    holder["driver"] = CentrelineDriver(session.sim)
    session.refresh()
    while len(session.telemetry.laps(0)) < 2:
        session.step()
    assert session.telemetry.best_lap(0)
    _fake_run(run, 2000)
    session.refresh()
    session.step()
    assert session.telemetry.best_lap(0) is None and session.telemetry.laps(0) == []


def test_active_runs_prefers_those_still_being_written(tmp_path):
    import os
    from f1sim.viewer.session import active_runs
    for i, name in enumerate(("ppo_old", "ppo_new", "sac_new")):
        _fake_run(tmp_path / name, 1000)
    os.utime(tmp_path / "ppo_old" / "progress.jsonl", (1, 1))
    assert [r.name for r in active_runs(tmp_path)] == ["ppo_new", "sac_new"]
    (tmp_path / "sac_new" / "last.zip").touch()  # written when training ends
    assert [r.name for r in active_runs(tmp_path)] == ["ppo_new"]


def test_live_session_moves_on_to_the_next_round(tmp_path):
    from f1sim.rl.store import write_manifest
    from f1sim.viewer.session import LiveSession
    _fake_run(tmp_path / "ppo_a", 1000)
    session = LiveSession("Monza", [tmp_path / "ppo_a"], lambda p: lambda o: np.zeros((len(o), 2)))
    session.refresh()
    assert session.new_round(tmp_path) == [] and session.new_round(tmp_path) == []
    write_manifest(tmp_path / "ppo_a", finished=True)
    assert session.new_round(tmp_path) == [] and session.new_round(tmp_path) == []  # nothing new: keep showing it
    _fake_run(tmp_path / "ppo_b", 2000)
    assert session.new_round(tmp_path) == []  # more may be starting
    _fake_run(tmp_path / "sac_b", 3000)
    assert session.new_round(tmp_path) == []
    runs = session.new_round(tmp_path)
    assert [r.name for r in runs] == ["ppo_b", "sac_b"]
    session.show(runs)
    session.refresh()
    session.step()
    assert session.sim.n_cars == 3 and "3k steps" in session.labels[1] and session.sim.names == ["Monza"]


def test_the_expert_can_be_a_rival_and_keeps_driving_after_a_change_of_circuit():
    from f1sim.sim.expert import ExpertDriver
    session = HumanSession("Monza", rivals=[("Expert", ExpertDriver)])
    for track in ("Monza", "Spielberg"):
        if track != "Monza":
            session.change_track(track)
        for _ in range(20 * 30):
            session.step(set())
        assert session.sim.travelled[1] > 1000 and not session.sim.off[1]


def test_live_session_says_where_a_run_never_trained_and_the_expert_still_laps(tmp_path):
    from f1sim.viewer.session import LiveSession
    _fake_run(tmp_path / "ppo_a", 1000)  # trained on Monza
    session = LiveSession("Monza", [tmp_path / "ppo_a"], lambda p: lambda o: np.tile([1.0, 1.0], (len(o), 1)))
    session.refresh()
    assert session.labels == ["ppo_a, 1k steps", "expert"]
    session.change_track("Monaco")
    session.refresh()
    assert "never trained here" in session.labels[0]
    for _ in range(20 * 95):
        session.step()
    assert session.sim.laps[1] == 1 and session.crashes[1] == 0 and session.crashes[0] > 3
