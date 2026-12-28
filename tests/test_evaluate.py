"""Tests for RL evaluation CLI, equal-steps edge cases, randomisation, and multi-seed job generation."""
import base64
import json
import pathlib
import pickle
import warnings
import zipfile

import gymnasium as gym
import numpy as np
import pytest

from f1sim.rl import algorithms, compare, env, evaluate, tune


def test_evaluate_main_reads_car_and_racing_config(tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"car": "f1-2025", "tracks": ["Spielberg"], "racing": False}))
    model = run / "best.zip"
    model.write_bytes(b"")

    def fake_load(path):
        def act(obs):
            return np.zeros((len(obs), 2), dtype=np.float32)
        act.racing = False
        act.extras = ()
        return act

    seen = {}
    monkeypatch.setattr(evaluate, "load_policy", fake_load)
    monkeypatch.setattr(evaluate, "timed_laps", lambda act, tracks, car: seen.update(car=car, tracks=tracks) or [
        {"track": "Spielberg", "clean": True, "flying_s": 65.0, "distance_laps": 2.0}
    ])
    monkeypatch.setattr(evaluate, "crash_rate", lambda act, tracks, car, cars, seed: 0.0)
    evaluate.main([str(model)])
    out = capsys.readouterr().out
    assert seen == {"car": "f1-2025", "tracks": ["Spielberg"]}
    assert "car: f1-2025" in out and "65.00s" in out


def test_evaluate_main_runs_racing_exam_when_racing(tmp_path, monkeypatch, capsys):
    from f1sim.rl import exam as exam_mod

    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"car": "f1-2025-calibrated", "tracks": ["Spielberg"], "racing": True}))
    model = run / "best.zip"
    model.write_bytes(b"")

    def fake_load(path):
        def act(obs):
            return np.zeros((len(obs), 2), dtype=np.float32)
        act.racing = True
        act.extras = ()
        return act

    class FakeExam:
        def __init__(self, tracks, car, seed, cars, extras):
            assert car == "f1-2025-calibrated" and tracks == ["Spielberg"]

        def measure(self, act):
            return {"crash_rate": 0.1, "passes": 0.5, "contacts": 0.2, "starts": 2000,
                    "laps": [{"track": "Spielberg", "clean": True, "flying_s": 68.0, "reference_s": 63.97, "distance_laps": 2.0}]}

    monkeypatch.setattr(evaluate, "load_policy", fake_load)
    monkeypatch.setattr(exam_mod, "RaceExam", FakeExam)
    evaluate.main([str(model)])
    out = capsys.readouterr().out
    assert "racing: True" in out and "passes/car/min: 0.50" in out


def test_at_equal_steps_flags_runs_with_only_step_zero(tmp_path):
    for name, steps in (("slow", [0, 50, 100]), ("fast", [0, 1_000_000])):
        folder = tmp_path / name
        folder.mkdir()
        rows = [{"minutes": float(i), "steps": s, "crash_rate": 1.0 if s == 0 else 0.1,
                 "laps": [{"track": "Spielberg", "clean": s > 0, "flying_s": 80.0 - 0.1 * s if s > 0 else None}]}
                for i, s in enumerate(steps)]
        (folder / "progress.jsonl").write_text("\n".join(map(json.dumps, rows)))
    picked = compare.at_equal_steps([tmp_path / "slow", tmp_path / "fast"])
    assert picked["slow"]["steps"] == 100 and "note" not in picked["slow"]
    assert picked["fast"]["steps"] == 0 and "note" in picked["fast"]


def test_episodes_randomise_varies_dynamic_car_conditions():
    plain = env.Episodes(["Spielberg"], 8, "f1-2025", 100, np.random.default_rng(0), randomise=False)
    varied = env.Episodes(["Spielberg"], 8, "f1-2025", 100, np.random.default_rng(0), randomise=True)
    for c in range(8):
        plain.spawn(c)
        varied.spawn(c)
    assert np.all(plain.sim.cond[:, 0] == 1.0) and np.all(plain.sim.cond[:, 6] == 1.0)
    assert not np.all(varied.sim.cond[:, 0] == 1.0)
    assert np.all((varied.sim.cond[:, 0] >= 0.90) & (varied.sim.cond[:, 0] <= 1.10))
    assert np.all((varied.sim.cond[:, 6] >= 0.95) & (varied.sim.cond[:, 6] <= 1.05))


def test_tune_stage_jobs_supports_multiple_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "winner", lambda algo, runs: "default")
    jobs, missing = tune.stage_jobs("racing_many", ["ppo"], seeds=[0, 1], runs=tmp_path)
    assert not missing and len(jobs) == 2
    assert jobs[0][jobs[0].index("--name") + 1] == "racing_many_ppo"
    assert "--seed" not in jobs[0]
    assert jobs[1][jobs[1].index("--name") + 1] == "racing_many_ppo_s1"
    assert jobs[1][jobs[1].index("--seed") + 1] == "1"
    assert "--randomise" in jobs[0]


class _PosixPathReduce:
    """Pickles as pathlib.PosixPath('/tmp/cloud') so Windows deserialization raises NotImplementedError."""

    def __reduce__(self):
        return (pathlib.PosixPath, ("/tmp/cloud",))


def _inject_posixpath_schedules(zip_path: pathlib.Path, keys: tuple[str, ...]) -> None:
    payload = base64.b64encode(pickle.dumps(_PosixPathReduce())).decode("ascii")
    tmp_zip = zip_path.with_suffix(".tmp.zip")
    with zipfile.ZipFile(zip_path, "r") as src, zipfile.ZipFile(tmp_zip, "w") as dst:
        for item in src.infolist():
            raw = src.read(item.filename)
            if item.filename == "data":
                data = json.loads(raw)
                for key in keys:
                    data[key] = {":serialized:": payload}
                raw = json.dumps(data).encode("utf-8")
            dst.writestr(item, raw)
    tmp_zip.replace(zip_path)


def test_load_policy_avoids_posixpath_warnings_for_sb3_schedules(tmp_path):
    from stable_baselines3 import PPO

    class _DummyEnv(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(4, dtype=np.float32), 0.0, False, False, {}

    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"algo": "ppo", "racing": False}))
    model_path = run / "best.zip"
    PPO("MlpPolicy", _DummyEnv(), n_steps=8, batch_size=4, n_epochs=1, device="cpu").save(model_path)
    _inject_posixpath_schedules(model_path, ("learning_rate", "lr_schedule", "clip_range"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        act = evaluate.load_policy(model_path)

    posix_warnings = [w for w in caught if "PosixPath" in str(w.message)]
    assert not posix_warnings, [str(w.message) for w in posix_warnings]
    actions = act(np.zeros((3, 4), dtype=np.float32))
    assert actions.shape == (3, 2)
    assert np.all(np.isfinite(actions))
    assert np.all((actions >= -1.0) & (actions <= 1.0))


def test_load_policy_skips_custom_objects_for_parallel_agents(tmp_path, monkeypatch):
    from f1sim.rl.parallel import ParallelAgent

    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"algo": "flashsac"}))
    model_path = run / "best.zip"
    model_path.write_bytes(b"")
    seen = {}

    class _FakeParallel(ParallelAgent):
        @classmethod
        def load(cls, path, device="cpu"):
            seen["args"] = (path, device)
            return cls.__new__(cls)

        def predict(self, obs, deterministic=True):
            return np.zeros((len(obs), 2), dtype=np.float32), None

    monkeypatch.setattr(algorithms, "model_class", lambda algo: _FakeParallel)
    act = evaluate.load_policy(model_path)
    assert seen == {"args": (model_path, "cpu")}
    assert np.all(act(np.zeros((2, 4), dtype=np.float32)) == 0.0)


@pytest.mark.parametrize(
    "rel_path",
    [
        "out/cloud_runs/racing_ppo/latest.zip",
        "out/cloud_runs/racing_apprentice/latest.zip",
    ],
)
def test_load_policy_live_cloud_checkpoints_zero_posixpath_warnings(rel_path):
    from f1sim.rl.racing import RacingEpisodes

    ckpt = pathlib.Path(__file__).resolve().parents[1] / rel_path
    if not ckpt.exists():
        pytest.skip(f"Cloud checkpoint missing: {ckpt}")
    config = json.loads((ckpt.parent / "config.json").read_text())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        act = evaluate.load_policy(ckpt)
    posix_warnings = [w for w in caught if "PosixPath" in str(w.message)]
    assert not posix_warnings, [str(w.message) for w in posix_warnings]
    field = RacingEpisodes(
        config["tracks"][0], 1, np.random.default_rng(0), config.get("car", "f1"),
        10**9, racers=1, rivals=0, extras=act.extras,
    )
    actions = act(field.observe())
    assert np.all(np.isfinite(actions))
    assert np.all((actions >= -1.0) & (actions <= 1.0))
