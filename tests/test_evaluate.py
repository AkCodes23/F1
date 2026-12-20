"""Tests for RL evaluation CLI, equal-steps edge cases, randomisation, and multi-seed job generation."""
import json

import numpy as np

from f1sim.rl import compare, env, evaluate, tune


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
            return {"crash_rate": 0.1, "passes": 0.5, "contacts": 0.2,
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
