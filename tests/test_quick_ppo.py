"""PPO's tries hang together over time, never get too narrow, and come back from a file."""
import numpy as np
import pytest
import torch

from f1sim.rl.algorithms import CREDIT, LEAST_LOG_STD, build, model_class
from f1sim.rl.driver import keep_driver, read_driver
from f1sim.rl.env import F1VecEnv
from f1sim.rl.quick_ppo import LinkedTries


def test_tries_hang_together_and_each_is_as_wide_as_asked():
    torch.manual_seed(0)
    tries = LinkedTries(2).proba_distribution(torch.ones(4000, 2), torch.log(torch.tensor([0.1, 0.5])))
    drawn = torch.stack([tries.sample() for _ in range(40)]) - 1
    assert drawn[-1].std(0) == pytest.approx([0.1, 0.5], rel=0.05) and abs(drawn[-1].mean()) < 0.02
    now, before = drawn[-1, :, 0], drawn[-2, :, 0]
    assert float((now * before).mean() / now.var()) == pytest.approx(LinkedTries.LINK, abs=0.05)
    assert tries.sample().shape == (4000, 2) and torch.equal(tries.mode(), torch.ones(4000, 2))


@pytest.mark.parametrize("algo", ["ppo", "apprentice"])
def test_upgraded_learners_credit_less_far_back_and_keep_trying(algo, tmp_path):
    torch.set_num_threads(1)
    env = F1VecEnv(["Spielberg"], 8, seed=0)
    model = build(algo, env, 0, lambda rate: lambda _=None: rate, "cpu", upgraded=True)
    assert model.gae_lambda == model.rollout_buffer.gae_lambda == CREDIT and isinstance(model.policy.action_dist, LinkedTries)
    with torch.no_grad():
        model.policy.log_std[:2] = -5.0
    model.taught, model.settling = True, False
    model.learn(8 * model.n_steps)
    assert float(model.policy.log_std[:2].min()) == pytest.approx(LEAST_LOG_STD)
    obs = env.reset()
    model.save(tmp_path / "m")
    again = model_class(algo).load(tmp_path / "m", device="cpu")
    assert np.allclose(again.predict(obs, deterministic=True)[0], model.predict(obs, deterministic=True)[0])


def test_a_driver_with_levelled_layers_is_the_same_in_plain_numpy(tmp_path):
    env = F1VecEnv(["Spielberg"], 4, seed=0)
    model = build("ppo", env, 0, float, "cpu", upgraded=True)
    for net in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
        assert any(isinstance(layer, torch.nn.LayerNorm) for layer in net)
    with torch.no_grad():
        model.policy.action_net.weight.mul_(50)
    obs = np.random.default_rng(0).normal(size=(50, env.observation_space.shape[0])).astype(np.float32)
    assert keep_driver(model, tmp_path / "d.npz")
    wanted = model.predict(obs, deterministic=True)[0]
    assert np.allclose(read_driver(tmp_path / "d.npz")(obs), wanted, atol=1e-5) and wanted.std() > 0.05


@pytest.mark.parametrize("algo", ["ppo", "apprentice"])
def test_steering_that_jumps_costs_and_only_within_one_drive(algo):
    torch.set_num_threads(1)
    model = build(algo, F1VecEnv(["Spielberg"], 8, seed=0), 0, lambda rate: lambda _=None: rate, "cpu", upgraded=True)
    assert model.calm > 0 and model.target_kl == (0.02 if algo == "ppo" else 0.01)
    model.taught, model.settling = True, False
    model.learn(8 * model.n_steps)
    starts = model.rollout_buffer.episode_starts
    model._experience()
    now, later = model._pairs
    assert len(now) == int((starts[1:] == 0).sum()) < 8 * (model.n_steps - 1)       # no pair over a new start
    assert torch.equal(now[1], later[0])                                            # one car, step after step
    assert float(model._jumps(now, now)) == 0
    with torch.no_grad():
        model.policy.action_net.weight.mul_(30)
    rough = float(model._jumps(now, later))
    model.policy.optimizer.zero_grad()
    model._jumps(now, later).backward()
    with torch.no_grad():
        for p in model.policy.parameters():
            if p.grad is not None:
                p -= 0.01 * p.grad / (p.grad.norm() + 1e-9)
    assert rough > 0 and float(model._jumps(now, later)) < rough


@pytest.mark.parametrize("algo", ["ppo", "apprentice"])
def test_at_the_start_of_a_stage_only_the_critic_learns(algo, monkeypatch):
    from f1sim.rl import resume
    from f1sim.rl.algorithms import build
    from f1sim.rl.env import F1VecEnv
    make = lambda: build(algo, F1VecEnv(["Spielberg"], 16, "f1", 0), 0, lambda rate: rate, "cpu", upgraded=True)
    first, second = make(), make()
    round_of = first.n_steps * 16
    monkeypatch.setattr(resume, "CRITIC_STEPS", round_of + 1)
    first.taught = True
    resume.load_learner(second, resume.learner_state(first), same_run=False)
    weights = lambda: {name: p.detach().clone() for name, p in second.policy.named_parameters()}
    for driver_learns in (False, True):
        before = weights()
        second.learn(round_of, reset_num_timesteps=False)
        moved = {name for name, now in weights().items() if not torch.equal(now, before[name])}
        assert any("value" in name for name in moved) and any("value" not in name for name in moved) == driver_learns
