"""CrossQ with weight normalisation: weights must not grow, and normalising must not change the driver."""
import copy

import numpy as np
import pytest
import torch

pytest.importorskip("sb3_contrib")

from sb3_contrib import CrossQ
from sb3_contrib.common.torch_layers import BatchRenorm1d
from stable_baselines3.common.buffers import NStepReplayBuffer
from stable_baselines3.common.logger import Logger

from f1sim.rl.algorithms import build, model_class
from f1sim.rl.crossq import _renorm, normalise, normalised_pairs
from f1sim.rl.env import F1VecEnv
from f1sim.rl.quick_sac import QuickMemory
from f1sim.rl.upgrades import POLICIES


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    made = build("crossq", F1VecEnv(["Spielberg"], 16, "f1", 0), 0, float, "cpu")
    made.learning_starts = 200
    made.learn(800)
    return made


def test_normalising_leaves_the_outputs_alone(model):
    obs = torch.rand(32, 28)
    pairs = normalised_pairs(model.actor)
    assert len(pairs) == 2
    model.policy.set_training_mode(False)
    before = model.actor(obs, deterministic=True).detach()
    with torch.no_grad():
        for linear, norm in pairs:  # blow the weights up as unchecked training does
            linear.weight *= 3
            linear.bias *= 3
            norm.ra_mean *= 3
            norm.ra_var *= 9
    normalise(pairs)
    assert torch.allclose(model.actor(obs, deterministic=True), before, atol=0.02)


def test_weights_keep_unit_length_while_training(model):
    for net, count in ((model.actor, 2), (model.critic, 4)):
        pairs = normalised_pairs(net)
        assert len(pairs) == count
        for linear, _ in pairs:
            length = torch.cat([linear.weight, linear.bias[:, None]], 1).norm(dim=1)
            assert torch.allclose(length, torch.ones_like(length), atol=1e-4)


def test_saved_driver_drives_the_same_after_loading(model, tmp_path):
    model.save(tmp_path / "m")
    again = model_class("crossq").load(tmp_path / "m", device="cpu")
    obs = np.random.default_rng(0).random((8, 28), dtype=np.float32)
    assert np.allclose(model.predict(obs, deterministic=True)[0], again.predict(obs, deterministic=True)[0], atol=1e-5)


def _with_memory(cars=32, steps=60, size=60):
    """An upgraded learner whose memory has gone round, so that the newest step lies in its middle."""
    made = build("crossq", F1VecEnv(["Spielberg"], cars, "f1", 0), 0, lambda rate: lambda _=None: rate, "cpu", upgraded=True)
    kept, rng = made.replay_buffer, np.random.default_rng(0)
    kept.buffer_size = size
    for name in ("observations", "next_observations", "actions", "rewards", "dones", "timeouts"):
        setattr(kept, name, getattr(kept, name)[:size])
    draw = lambda *shape: rng.normal(size=(cars, *shape)).astype(np.float32)
    for _ in range(steps + 7):
        done = rng.random(cars) < 0.1
        cut = [{"TimeLimit.truncated": bool(d and rng.random() < 0.5)} for d in done]
        kept.add(draw(28), draw(28), np.tanh(draw(2)), draw(), done, cut)
    made.set_logger(Logger(None, []))
    return made


def test_quick_memory_gives_the_samples_of_the_usual_one():
    kept = _with_memory().replay_buffer
    assert type(kept) is QuickMemory and kept.full and kept.pos == 7
    np.random.seed(3)
    quick = kept.sample(4000)
    np.random.seed(3)
    kept.__class__ = NStepReplayBuffer
    usual = kept.sample(4000)
    for a, b in zip(quick, usual, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype and torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("settled", [False, True])
def test_quick_normalisation_equals_the_usual_one(settled):
    torch.manual_seed(0)
    usual = BatchRenorm1d(6, warmup_steps=0 if settled else 100)
    usual.steps += 1
    with torch.no_grad():
        usual.ra_mean.uniform_(-1, 1), usual.ra_var.uniform_(0.2, 2), usual.scale.uniform_(0.5, 2), usual.bias.uniform_(-1, 1)
    quick, x = copy.deepcopy(usual), 2 * torch.randn(20_000, 6) + 0.5
    for learns in (True, False):
        given = x.clone().requires_grad_(), x.clone().requires_grad_()
        usual.train(learns)
        out = usual(given[0]), _renorm(quick, given[1], learns)
        for value in out:
            (value**3).sum().backward()
        assert torch.allclose(*out, atol=2e-3)
        assert (given[0].grad - given[1].grad).abs().max() < 0.03 * given[0].grad.abs().mean()
        assert torch.allclose(usual.scale.grad, quick.scale.grad, rtol=1e-2)
        for name in ("ra_mean", "ra_var", "steps"):
            assert torch.allclose(getattr(usual, name), getattr(quick, name), atol=1e-4)


def test_quick_learning_step_goes_where_the_usual_one_goes(monkeypatch):
    monkeypatch.setattr("f1sim.rl.crossq.JUMPS", (0.0, 0.0))     # the usual one has no price on jumping steering
    monkeypatch.setattr("f1sim.rl.crossq.PULL", 0.0)
    monkeypatch.delitem(POLICIES, "crossq")                      # its own networks
    made = _with_memory()
    made.half = False
    start, ends = copy.deepcopy(made.get_parameters()), []
    weights = lambda: torch.cat([p.detach().flatten().clone() for p in made.policy.parameters()])
    before = weights()
    for learn in (CrossQ.train, type(made).train):
        made.set_parameters(copy.deepcopy(start))
        made._n_updates = 0
        torch.manual_seed(1)
        np.random.seed(1)
        learn(made, 6, 1024)
        ends.append(weights())
    assert (ends[0] - ends[1]).abs().mean() < 0.1 * (ends[0] - before).abs().mean()


def test_it_starts_to_learn_with_little_reward_for_being_random():
    made = build("crossq", F1VecEnv(["Spielberg"], 4, "f1", 0), 0, float, "cpu")
    assert made.log_ent_coef.exp().item() == pytest.approx(0.01)
    assert (made.batch_size, made.gradient_steps) == (2048, 2)


def test_tries_are_held_for_some_steps_and_a_kept_driver_does_without_them(tmp_path):
    made = build("crossq", F1VecEnv(["Spielberg"], 16, "f1", 0), 0, lambda rate: lambda _=None: rate, "cpu", upgraded=True)
    made._last_obs, made.num_timesteps = made.env.reset(), 10**6
    torch.manual_seed(0)
    tries = [made._sample_action(0, None, 16)[0] for _ in range(60)]
    moved = [not np.array_equal(a, b) for a, b in zip(tries, tries[1:])]
    assert 5 < sum(moved) < 55      # the same sight gives the same action for as long as a try is held
    assert made.target_entropy == -1.0
    made.save(tmp_path / "m")
    again = model_class("crossq").load(tmp_path / "m", device="cpu")
    assert again._hold == 0 and np.allclose(again.predict(made._last_obs, deterministic=True)[0], made.predict(made._last_obs, deterministic=True)[0])
