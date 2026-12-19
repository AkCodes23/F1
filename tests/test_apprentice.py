"""The learning version of the expert: copies it first, then improves by driving, all inside one time budget."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from f1sim.rl import tune
from f1sim.rl.algorithms import build, model_class
from f1sim.rl.apprentice import returns_of
from f1sim.rl.env import F1VecEnv
from f1sim.rl.train import _BudgetCallback
from f1sim.sim.expert import ExpertDriver


class _Steps:
    """Stands in for the time budget: progress grows with simulation steps."""

    def __init__(self, total):
        self.total, self.calls, self.seen = total, 0, []

    @property
    def progress(self):
        return min(1.0, self.calls / self.total)

    def __call__(self, model, steps):
        self.calls += 1
        self.seen.append(steps)
        return self.calls < self.total


def test_returns_stop_at_the_end_of_an_episode():
    reward = np.array([[1.0], [1.0], [1.0]])
    done = np.array([[False], [True], [False]])
    assert returns_of(reward, done, np.array([10.0]), 0.5)[:, 0].tolist() == [1.5, 1.0, 6.0]


def test_lessons_bring_it_close_to_the_expert(tmp_path):
    torch.set_num_threads(2)
    env = F1VecEnv(["Spielberg"], 64, "f1", 0)
    model = build("apprentice", env, 0, lambda rate: rate, "cpu", "long")
    budget = _Steps(4000)

    def error():
        for c in range(64):
            env.episodes.spawn(c)
        return np.abs(model.predict(env.sim.observe(), deterministic=True)[0] - ExpertDriver(env.sim).act()).mean()

    before = error()
    model.teach(budget)
    assert budget.progress == pytest.approx(model.lesson_share, abs=0.08)
    assert error() < 0.35 * before
    assert budget.seen == sorted(budget.seen)
    model.save(tmp_path / "best")
    again = model_class("apprentice").load(tmp_path / "best.zip", device="cpu")
    obs = env.sim.observe()
    assert again.predict(obs, deterministic=True)[0] == pytest.approx(model.predict(obs, deterministic=True)[0])


def test_it_carries_on_learning_by_itself_until_the_budget_is_used_up():
    env = F1VecEnv(["Spielberg"], 64, "f1", 0)
    model = build("apprentice", env, 0, lambda rate: rate, "cpu")
    budget = _Steps(1500)
    model.learn(10**12, callback=_BudgetCallback(budget))
    assert budget.calls == 1500 and model._n_updates > 0
    assert budget.seen == sorted(budget.seen)


def test_an_algorithm_tuned_alone_tries_its_variants_side_by_side():
    assert [len(jobs) for jobs in tune.rounds(["apprentice"])] == [5]
