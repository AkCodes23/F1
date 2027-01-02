"""The leaner SAC and TQC: the same sums as the originals of Stable-Baselines3, and two plain faults that stay repaired."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sb3_contrib")

from sb3_contrib import TQC
from sb3_contrib.common.utils import quantile_huber_loss
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import NStepReplayBuffer

from f1sim.rl.algorithms import build, model_class
from f1sim.rl.driver import keep_driver, read_driver
from f1sim.rl.env import F1VecEnv
from f1sim.rl.quick_sac import QuickMemory, QuickSAC, QuickTQC, jumps, quantile_pull
from f1sim.rl.resume import learner_state, load_learner


@pytest.mark.parametrize("original, quick", [(SAC, QuickSAC), (TQC, QuickTQC)])
def test_the_leaner_learners_learn_what_the_originals_learn(original, quick, monkeypatch):
    monkeypatch.setattr("f1sim.rl.quick_sac.JUMPS", (0.0, 0.0))     # the originals have no price on jumping steering
    torch.set_num_threads(1)
    ends = []
    for kind, memory in ((original, NStepReplayBuffer), (quick, QuickMemory)):
        model = kind("MlpPolicy", F1VecEnv(["Spielberg"], 8, seed=3), learning_starts=100, batch_size=64, gradient_steps=2, train_freq=1,
                     replay_buffer_class=memory, replay_buffer_kwargs={"n_steps": 3, "gamma": 0.99}, buffer_size=400, seed=5, device="cpu")
        start = torch.cat([p.detach().flatten().clone() for p in model.policy.parameters()])
        model.learn(600)        # the memory is full before the end
        ends.append((torch.cat([p.detach().flatten() for p in model.policy.parameters()]), model.log_ent_coef.item(), model._n_updates))
    assert (ends[0][0] - start).abs().mean() > 1e-4 and ends[0][2] == ends[1][2]
    assert (ends[0][0] - ends[1][0]).abs().mean() < 1e-2 * (ends[0][0] - start).abs().mean()
    assert ends[0][1] == pytest.approx(ends[1][1], rel=1e-4)


@pytest.mark.parametrize("full", [False, True])
def test_the_memory_gives_the_samples_of_the_original(full):
    env, rng, found = F1VecEnv(["Spielberg"], 6), np.random.default_rng(0), []
    kept = [kind(120, env.observation_space, env.action_space, "cpu", 6, n_steps=3, gamma=0.9) for kind in (NStepReplayBuffer, QuickMemory)]
    for _ in range(33 if full else 15):
        done = rng.random(6) < 0.3
        infos = [{"TimeLimit.truncated": bool(d and rng.random() < 0.5)} for d in done]
        step = [rng.normal(size=size).astype(np.float32) for size in ((6, 28), (6, 28), (6, 2), 6)]
        for memory in kept:
            memory.add(*step, done, infos)
    for memory in kept:
        np.random.seed(1)
        found.append(memory.sample(3000))
    assert kept[0].full == full
    for name in ("observations", "actions", "next_observations", "dones", "rewards", "discounts"):
        one, other = (getattr(batch, name) for batch in found)
        assert one.shape == other.shape and torch.allclose(one, other, atol=1e-6), name


def test_the_pull_of_the_targets_is_the_gradient_of_the_loss_of_tqc():
    torch.manual_seed(0)
    quantiles = (torch.randn(300, 2, 25) * 2).requires_grad_()
    target = (torch.randn(300, 46) * 2 + 20 * torch.randn(300, 1)).sort(1)[0]
    target[:20] = target[:20, :1]                # after a crash all targets are the same
    quantiles.data[20:40, 0] = target[20:40, :25]      # and some are met exactly
    quantile_huber_loss(quantiles, target[:, None], sum_over_quantiles=False).backward()
    assert torch.allclose(quantile_pull(quantiles.detach(), target), quantiles.grad, atol=1e-5 * float(quantiles.grad.abs().max()))


@pytest.mark.parametrize("algo", ["sac", "tqc"])
def test_a_learner_that_goes_on_fills_its_memory_by_driving_itself(algo, monkeypatch):
    env = F1VecEnv(["Spielberg"], 4, seed=1)
    first, second = (build(algo, env, seed, float, "cpu", upgraded=True) for seed in (0, 1))
    first._n_updates = 7
    load_learner(second, learner_state(first), same_run=False)
    asked, answer = [], second.actor.get_action_dist_params
    monkeypatch.setattr(second.actor, "get_action_dist_params", lambda obs: (asked.append(len(obs)), answer(obs))[1])
    second._last_obs = env.reset()
    second._sample_action(second.learning_starts, n_envs=4)
    fresh = build(algo, env, 0, float, "cpu", upgraded=True)
    fresh._last_obs = second._last_obs
    assert second.num_timesteps < second.learning_starts and asked == [4]
    assert np.abs(fresh._sample_action(fresh.learning_starts, n_envs=4)[0]).max() > 0.1      # random, as it knows nothing yet


@pytest.mark.parametrize("algo", ["sac", "tqc"])
def test_exploring_is_not_worth_more_than_driving_and_processors_learn_in_small_batches(algo):
    env = F1VecEnv(["Spielberg"], 4, seed=1)
    plain, upgraded, eager = (build(algo, env, 0, float, "cpu", variant, upgraded=u) for variant, u in (("default", False), ("default", True), ("eager", True)))
    assert upgraded.log_ent_coef.exp().item() == pytest.approx(0.01) and plain.log_ent_coef.exp().item() == pytest.approx(1.0)
    assert (plain.batch_size, plain.gradient_steps) == (4096, 2) and (upgraded.batch_size, upgraded.gradient_steps, upgraded.tau) == (1024, 1, 0.01)
    assert eager.gradient_steps == 2 and upgraded.replay_buffer.gamma == upgraded.gamma


def test_a_change_of_steering_costs_ten_times_one_of_the_pedals_and_later_switches_cost_nothing():
    now, later = torch.zeros(4, 5, requires_grad=True), torch.zeros(4, 5, requires_grad=True)
    price = lambda k: jumps(now, later + 9 * torch.eye(5)[k]).item()
    assert price(0) == pytest.approx(10 * price(1)) and price(1) > 0.01 and price(2) == price(4) == 0
    jumps(now + 0.5, later).backward()
    assert (now.grad[:, 0] > 0).all() and later.grad is None        # today's answer comes closer to the next one, not the other way round


@pytest.mark.parametrize("algo", ["sac", "tqc", "crossq"])
def test_the_normalised_networks_learn_stay_at_length_one_and_come_back_from_a_file(algo, tmp_path):
    torch.set_num_threads(1)
    env = F1VecEnv(["Spielberg"], 16, seed=1)
    model = build(algo, env, 0, lambda rate: lambda _=None: rate, "cpu", upgraded=True)
    model.batch_size, model.learning_starts = 64, 320
    follower = model.critic_target if algo != "crossq" else model.critic       # CrossQ has no slow copy
    start = [p.detach().clone() for p in follower.parameters()]
    model.learn(1600)
    assert model._n_updates > 50 and all(bool(p.isfinite().all()) for p in model.policy.parameters())
    for net in (model.actor.net, model.critic.net):
        assert torch.allclose(net.embed.weight.norm(dim=-1), torch.ones(()), atol=1e-5)
    assert any(not torch.equal(a, b) for a, b in zip(start, follower.parameters()))
    obs = env.reset()
    model.save(tmp_path / "m")
    again = model_class(algo).load(tmp_path / "m", device="cpu")
    wanted = model.predict(obs, deterministic=True)[0]
    assert np.allclose(again.predict(obs, deterministic=True)[0], wanted, atol=0.02)         # 16-bit products only while learning
    assert keep_driver(again, tmp_path / "d.npz")
    assert np.allclose(read_driver(tmp_path / "d.npz")(obs), again.predict(obs, deterministic=True)[0], atol=1e-4)


@pytest.mark.parametrize("algo", ["sac", "tqc", "crossq", "flashsac", "fasttd3"])
def test_at_the_start_of_a_stage_only_the_critic_learns(algo, monkeypatch):
    from f1sim.rl import resume
    monkeypatch.setattr(resume, "CRITIC_FIRST", 4)
    monkeypatch.setattr(resume, "STAGE_STEPS", 12)
    env = F1VecEnv(["Spielberg"], 4, seed=1)
    first, second = (build(algo, env, seed, float, "cpu", upgraded=True) for seed in (0, 1))
    load_learner(second, learner_state(first), same_run=False)
    parts = second if hasattr(second, "explore") else second.policy
    driver, critic = ([p.detach().clone() for p in net.parameters()] for net in (parts.actor, parts.critic))

    def same(net, kept) -> bool:
        return all(torch.equal(a, b) for a, b in zip(net.parameters(), kept))

    if hasattr(second, "explore"):
        assert second.refill == 12 and second.driver_waits == first.updates + 4
        obs = env.reset()
        for step in range(16):
            action = second.explore(obs)
            later, reward, done, _ = env.step(action)
            second.observe(obs, action, reward, later, done, np.zeros(4))
            obs = later
            if step in (10, 12):
                second.learn(0.0)
                assert same(parts.critic, critic) == (step == 10) and same(parts.actor, driver)
        for _ in range(3):
            second.learn(0.0)
    else:
        assert second.learning_starts == 12 * 4 and second.driver_waits == first._n_updates + 4
        second.learn(13 * 4)
        second.train(2, 8)
        assert not same(parts.critic, critic) and same(parts.actor, driver)
        second.train(6, 8)
    assert not same(parts.actor, driver)
