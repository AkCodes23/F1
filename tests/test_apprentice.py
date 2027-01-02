"""The learning version of the expert: copies it first, then improves by driving, all inside one time budget."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from f1sim.rl import tune
from f1sim.rl.algorithms import build, model_class
from f1sim.rl.apprentice import SETTLE_SHARE, returns_of
from f1sim.rl.quick_ppo import EASING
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


def test_a_run_that_only_ran_out_of_time_was_worth_more_than_a_crash():
    model = build("apprentice", F1VecEnv(["Spielberg"], 2, "f1", 0), 0, lambda rate: rate, "cpu", gamma=0.5)
    model.policy.predict_values = lambda obs: 8 * obs[:, :1]
    seen, shown, both = np.ones((2, 3), dtype=np.float32), np.zeros((2, 2)), np.array([True, True])
    steps = [(seen, shown, np.ones(2, dtype=np.float32), done) for done in (both, ~both)]
    _, _, returns = model._prepare(steps, seen, [(0, 1, 2 * seen[0])])     # car 0 crashed in the first step, the time of car 1 was up
    assert returns.tolist() == [1.0, 9.0, 5.0, 5.0]


def test_lessons_hand_over_what_was_seen_last_when_time_runs_out(monkeypatch):
    env = F1VecEnv(["Spielberg"], 4, "f1", 0)
    env.episodes.episode_steps = 50
    model, found = build("apprentice", env, 0, lambda rate: rate, "cpu"), []
    prepare = model._prepare
    monkeypatch.setattr(model, "_prepare", lambda block, last, cut: found.append((block, cut)) or prepare(block, last, cut))
    model.teach(_Steps(1000))
    block, cut = found[0]
    assert cut and all(block[step][3][car] for step, car, _ in cut)
    assert all(np.abs(seen - block[step][0][car]).max() < 1 for step, car, seen in cut)


def test_lessons_may_take_half_of_the_time_and_still_count():
    model = build("apprentice", F1VecEnv(["Spielberg"], 4), 0, float, "cpu", keep_lessons=1.0)
    model.lesson_share, model._blocks, model._budget = 0.5, [(torch.zeros(1), torch.zeros(1), None)], type("Clock", (), {"progress": 0.6})
    assert model._lesson() == ()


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


def test_after_the_lessons_only_the_critic_learns_for_a_while():
    from f1sim.rl.resume import learner_state, load_learner
    make = lambda: build("apprentice", F1VecEnv(["Spielberg"], 64, "f1", 0), 0, lambda rate: rate, "cpu")
    model, other = make(), make()
    model.taught = True
    model.learn(model.n_steps * 64)     # gathers something to learn from
    model.settling = True
    weights = lambda: {name: p.detach().clone() for name, p in model.policy.named_parameters()}
    for progress, driver_learns in ((model.lesson_share + 0.5 * SETTLE_SHARE, False), (model.lesson_share + 2 * SETTLE_SHARE, True)):
        before, model._budget = weights(), SimpleNamespace(progress=progress)
        load_learner(other, learner_state(model), same_run=True)
        assert other.settling                   # a run that goes on elsewhere does not let the driver learn too early
        model.train()
        moved = {name for name, now in weights().items() if not torch.equal(now, before[name])}
        assert any("value" in name for name in moved) and any("value" not in name for name in moved) == driver_learns
    assert not model.settling
    load_learner(other, learner_state(model) | {"settling": True}, same_run=False)
    assert not other.settling                   # the next stage starts with a critic that knows the driver


@pytest.mark.parametrize("algo", ["ppo", "apprentice"])
def test_a_driver_that_went_far_enough_takes_smaller_steps_and_the_critic_learns_on(algo):
    from f1sim.rl.resume import learner_state, load_learner
    make = lambda: build(algo, F1VecEnv(["Spielberg"], 16, "f1", 0), 0, lambda left: 1e-3, "cpu")
    model, other = make(), make()
    model.taught = True
    model.learn(model.n_steps * 16)
    improved = []
    improve = model._improve
    model._improve = lambda: (improved.append(model.policy.action_net.weight.requires_grad), improve())
    model.ease = 1.0
    for limit, share in ((1e-9, 1 / EASING), (1e-9, 1 / EASING**2), (1e9, 1 / EASING), (1e9, 1.0), (1e9, 1.0)):
        model.target_kl = limit
        improved.clear()
        model.train()
        assert model.ease == pytest.approx(share)
        batches = model.n_epochs * -(-model.n_steps * 16 // model.batch_size)
        assert len(improved) >= batches - 1 and (sum(improved) <= 1 if limit < 1 else all(improved))
        assert model.policy.action_net.weight.requires_grad
    model.ease = 0.5
    load_learner(other, learner_state(model), same_run=True)
    assert other.ease == 0.5


@pytest.mark.parametrize("algo", ["ppo", "apprentice"])
def test_rounds_of_learning_are_large_and_gentle(algo):
    made = build(algo, F1VecEnv(["Spielberg"], 128), 0, float, "cpu")
    assert (made.n_steps, made.batch_size, made.target_kl) == (512, 8192, 0.01)


def test_an_algorithm_tuned_alone_tries_its_variants_side_by_side():
    assert [len(jobs) for jobs in tune.rounds(["apprentice"])] == [5]
