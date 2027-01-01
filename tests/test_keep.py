"""A run in a shared folder: whole copies only, one computer at a time, and its memory with it."""
import json
import time

import numpy as np
import pytest
import torch

from f1sim.rl import keep
from f1sim.rl.algorithms import build
from f1sim.rl.env import F1VecEnv
from f1sim.rl.memory import load_memory, save_memory
from f1sim.rl.replay import Replay


def a_run(runs, text="one"):
    folder = runs / "drive_ppo"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(text)
    return folder


def test_another_computer_goes_on_once_the_first_is_silent(tmp_path, monkeypatch):
    shared, folder = tmp_path / "shared", a_run(tmp_path / "a")
    (folder / keep.MEMORY).write_bytes(b"memory")
    keep.give(folder, shared, "A", steps=5)
    with pytest.raises(keep.Taken):
        keep.take("drive_ppo", tmp_path / "b", shared, "B")
    monkeypatch.setattr(keep, "HELD_S", -1.0)
    (tmp_path / "b" / "drive_ppo").mkdir(parents=True)
    (tmp_path / "b" / "drive_ppo" / "old.zip").touch()
    assert keep.take("drive_ppo", tmp_path / "b", shared, "B")
    assert sorted(p.name for p in (tmp_path / "b" / "drive_ppo").iterdir()) == ["config.json", keep.MEMORY]
    with pytest.raises(keep.Taken):     # the first one wakes up and is out of date
        keep.give(folder, shared, "A")
    keep.give(a_run(tmp_path / "b", "two"), shared, "B")
    keep.let_go("drive_ppo", shared, "B")
    assert keep.note_of("drive_ppo", shared)["at"] == 0
    assert not keep.take("nobody", tmp_path / "b", shared, "B")


def test_a_damaged_copy_gives_way_to_the_one_before(tmp_path):
    shared = tmp_path / "shared"
    for text in ("one", "two", "three"):
        keep.give(a_run(tmp_path / "a", text), shared, "A")
    newest = keep.note_of("drive_ppo", shared)["which"]
    (shared / f"drive_ppo.{newest}.tar").write_bytes(b"half")
    assert keep.take("drive_ppo", tmp_path / "b", shared, "A")
    assert (tmp_path / "b" / "drive_ppo" / "config.json").read_text() == "two"
    keep.give(a_run(tmp_path / "b", "four"), shared, "A")       # goes over the damaged one
    assert keep.note_of("drive_ppo", shared)["which"] == newest


def test_a_finished_run_is_free_for_all_and_leaves_no_memory(tmp_path):
    folder = a_run(tmp_path / "a")
    keep.give(folder, tmp_path / "s", "A", finished=True)
    assert keep.take("drive_ppo", tmp_path / "b", tmp_path / "s", "B") and keep.note_of("drive_ppo", tmp_path / "s")["who"] == "A"


class _Learner:
    def __init__(self, steps=7):
        self.replay, self.steps = None, steps

    def make_replay(self):
        return Replay(self.steps, 3, 4, 2, "cpu", 0.99, 2)


def test_the_memory_of_the_parallel_learners_comes_back(tmp_path):
    first, rng = _Learner(), torch.Generator().manual_seed(0)
    first.replay, obs = first.make_replay(), torch.rand(3, 4, generator=rng)
    for k in range(10):                                         # goes round once
        over = (torch.rand(3, generator=rng) < 0.3).float()
        later = torch.rand(3, 4, generator=rng)
        first.replay.add(obs, torch.rand(3, 2, generator=rng), torch.rand(3, generator=rng), later, over * (k % 2), over)
        obs = torch.where(over[:, None] > 0, torch.rand(3, 4, generator=rng), later)
    assert save_memory(first, tmp_path / "m.pt")
    second = _Learner()
    assert load_memory(second, tmp_path / "m.pt")
    order = (torch.arange(7) + first.replay._at) % 7
    for name in ("obs", "next_obs", "action", "reward", "terminated"):
        assert torch.allclose(getattr(second.replay, name), getattr(first.replay, name)[order], atol=1e-3), name
    assert torch.equal(second.replay.ended[:-1], first.replay.ended[order][:-1]) and second.replay.ended[-1].all()
    assert not load_memory(_Learner(5), tmp_path / "m.pt") and not load_memory(second, tmp_path / "none.pt")


@pytest.mark.parametrize("algo", ["sac", "crossq"])
def test_the_memory_of_the_other_learners_comes_back(algo, tmp_path):
    made = [build(algo, F1VecEnv(["Spielberg"], 4, seed=s), s, float, "cpu", upgraded=True) for s in (0, 1)]
    made[0].learning_starts = 10**9
    made[0].learn(4 * 40)
    assert save_memory(made[0], tmp_path / "m.pt") and load_memory(made[1], tmp_path / "m.pt")
    old, new = made[0].replay_buffer, made[1].replay_buffer
    assert new.pos == old.pos == 40
    for name in ("observations", "next_observations", "actions", "rewards"):
        assert np.allclose(getattr(new, name)[:40], getattr(old, name)[:40], atol=2e-3, rtol=1e-3), name
    assert (new.dones[39] == 1).all()
    made[1].learning_starts, made[1].batch_size = 0, 32
    made[1].learn(4 * 3)                                        # and it learns from it
