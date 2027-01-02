"""The environment spread over processes: the same numbers as in one."""
import json

import numpy as np
import pytest

from f1sim.rl.exam import RaceExam
from f1sim.rl.racing_env import RacingVecEnv
from f1sim.rl.split import SplitRacingVecEnv, split

CAR, TRACKS = "f1-2025-calibrated", ["Spielberg", "Monza", "Budapest"]


def test_circuits_are_shared_out_in_order():
    assert split(["a", "b", "c"], 2) == [(0, ["a", "b"]), (2, ["c"])]
    assert split(["a"], 4) == [(0, ["a"])]


def test_the_split_environment_gives_the_numbers_of_the_whole_one():
    whole, parts = RacingVecEnv(TRACKS, 24, CAR, seed=5), SplitRacingVecEnv(TRACKS, 24, CAR, seed=5, processes=2)
    try:
        assert parts.observation_space == whole.observation_space and parts.action_space == whole.action_space
        whole.grow(0.3), parts.grow(0.3)
        assert np.array_equal(whole.reset(), parts.reset())
        rng, ended, teach = np.random.default_rng(0), 0, (whole.teacher(), parts.teacher())
        for _ in range(150):
            assert np.array_equal(teach[0](), teach[1]())
            actions = rng.uniform(-1, 1, (24, 2)).astype(np.float32) * [0.3, 1.0]
            a, b = whole.step(actions), parts.step(actions)
            assert all(np.array_equal(x, y) for x, y in zip(a[:3], b[:3]))
            assert [sorted(info) for info in a[3]] == [sorted(info) for info in b[3]]
            ended += a[2].sum()
        assert ended > 0
    finally:
        parts.close()


def test_the_split_exam_gives_the_marks_of_the_whole_one(tmp_path):
    from f1sim.rl.algorithms import build
    from f1sim.rl.evaluate import load_policy
    env = RacingVecEnv(TRACKS, 12, CAR)
    build("ppo", env, 0, float, "cpu").save(tmp_path / "best")
    (tmp_path / "config.json").write_text(json.dumps({"algo": "ppo", "racing": True}))
    whole, parts = RaceExam(TRACKS, CAR).measure(load_policy(tmp_path / "best.zip")), SplitRacingVecEnv(TRACKS, 12, CAR, processes=2)
    try:
        found = parts.measure_file(tmp_path / "best.zip")
    finally:
        parts.close()
    assert found["laps"] == whole["laps"]
    assert {k: found[k] for k in ("crash_rate", "passes", "contacts")} == pytest.approx({k: whole[k] for k in ("crash_rate", "passes", "contacts")})


def test_training_among_others_uses_the_processes_and_judges_the_saved_model(tmp_path, monkeypatch):
    import sys
    from f1sim.rl import train
    monkeypatch.chdir(tmp_path)
    grown, grow = [], SplitRacingVecEnv.grow
    monkeypatch.setattr(SplitRacingVecEnv, "grow", lambda env, p, *price: (grown.append(p), grow(env, p, *price)))
    monkeypatch.setattr(sys, "argv", ["train", "--racing", "--car", CAR, "--tracks", "Spielberg", "Monza", "--extras", "past",
                                      "--minutes", "0.05", "--evaluations", "1", "--threads", "1", "--processes", "2", "--name", "x"])
    train.main()
    row = json.loads((tmp_path / "runs/x/progress.jsonl").read_text().splitlines()[0])
    assert [lap["track"] for lap in row["laps"]] == ["Spielberg", "Monza"] and "contacts" in row
    assert grown[0] == 0.0 and grown[-1] > 0.5 and sorted(grown) == grown
    assert json.loads((tmp_path / "runs/x/manifest.json").read_text())["finished"]


def test_a_fault_in_a_process_is_reported():
    with pytest.raises(RuntimeError, match="Atlantis"):
        SplitRacingVecEnv(["Atlantis"], 4, CAR)


def test_kinds_of_start_and_circuits_come_back_from_the_processes(tmp_path):
    from f1sim.race.cockpit import SEEN
    from f1sim.rl.algorithms import build
    extras = tuple(sorted(SEEN))
    env = SplitRacingVecEnv(TRACKS, 24, CAR, seed=1, processes=2, extras=extras, episode_steps=60)
    build("ppo", env, 0, float, "cpu").save(tmp_path / "best")
    (tmp_path / "config.json").write_text(json.dumps({"algo": "ppo", "racing": True, "extras": extras}))
    try:
        env.reset()
        ended = sum(env.step(np.zeros((24, 4), np.float32))[2].sum() for _ in range(130))
        kinds = env.starts()
        assert sum(kind["ended"] for kind in kinds.values()) == ended > 0 and all(kind["lost"] <= kind["ended"] for kind in kinds.values())
        assert not any(kind["ended"] for kind in env.starts().values())
        found = env.measure_file(tmp_path / "best.zip")
    finally:
        env.close()
    assert [row["track"] for row in found["circuits"]] == TRACKS
    assert all(np.isfinite(found[name]) for name in ("near_misses", "steering", "wear"))
