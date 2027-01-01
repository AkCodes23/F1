"""Training code: the learners learn, files round-trip, the budget is respected and scores are fair."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from dataclasses import replace

from f1sim.rl import evaluate, train
from f1sim.rl.parallel import AGENTS, Replay, project_returns


def test_projected_returns_keep_their_mean_and_total():
    support = torch.linspace(-5, 5, 101)
    log_probs = torch.randn(4, 101).log_softmax(-1)
    reward, discount = torch.tensor([0.0, 0.5, -0.3, 1.0]), torch.tensor([0.5, 0.5, 0.5, 0.0])
    out = project_returns(log_probs, reward, discount, support)
    assert out.sum(-1) == pytest.approx(torch.ones(4), abs=1e-5)
    assert out @ support == pytest.approx(reward + discount * (log_probs.exp() @ support), abs=1e-4)


def test_replay_overwrites_the_oldest_and_samples_only_what_is_filled():
    r = Replay(3, 2, 1, 1, "cpu")
    for k in range(1, 5):
        r.add(*[torch.full((2, 1), float(k))] * 2, torch.full((2,), float(k)), torch.full((2, 1), float(k)), torch.zeros(2))
    assert set(r.sample(200)[2].tolist()) == {2.0, 3.0, 4.0}


@pytest.mark.parametrize("name", sorted(AGENTS))
def test_parallel_learners_solve_a_one_step_task(name, tmp_path):
    """Reward is highest when the action copies the observation."""
    torch.manual_seed(0)
    rng, cls = np.random.default_rng(0), AGENTS[name]
    agent = cls(2, 2, settings=replace(cls.defaults, cars=64, batch=256, buffer_steps=200, rate=1e-3, updates_per_step=2))
    for _ in range(500):
        obs = rng.uniform(-0.8, 0.8, (64, 2)).astype(np.float32)
        action = agent.explore(obs)
        reward = 1 - 2 * np.abs(action - obs).sum(axis=1)
        agent.observe(obs, action, reward, obs, np.ones(64), np.zeros(64))
        agent.learn(0.0)
    obs = rng.uniform(-0.7, 0.7, (200, 2)).astype(np.float32)
    assert np.abs(agent.predict(obs)[0] - obs).mean() < 0.15
    agent.save(tmp_path / "best")
    assert cls.load(tmp_path / "best.zip").predict(obs)[0] == pytest.approx(agent.predict(obs)[0], abs=1e-5)


@pytest.mark.parametrize("algo", train.ALGORITHMS)
def test_every_algorithm_trains_saves_and_drives(algo, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["f1sim-train", "--algo", algo, "--minutes", "0.03", "--evaluations", "1",
                                     "--threads", "2", "--name", "any name", "--device", "cpu"])
    train.main()
    run = tmp_path / "runs" / "any name"
    rows = [json.loads(line) for line in (run / "progress.jsonl").read_text().splitlines()]
    assert rows and 0 <= rows[0]["crash_rate"] <= 1 and "updates" in rows[-1]
    action = evaluate.load_policy(run / "latest.zip")(np.zeros((3, 28), dtype=np.float32))
    assert action.shape == (3, 2) and np.abs(action).max() <= 1


def test_reported_crash_rate_uses_other_starts_than_model_selection():
    assert evaluate.REPORT_SEED != evaluate.SELECTION_SEED
    assert evaluate.REPORT_CARS >= 200


def test_crash_rate_is_one_for_a_driver_that_steers_off_and_counts_stalls():
    assert evaluate.crash_rate(lambda o: np.tile([1.0, 1.0], (len(o), 1)), ["Monza"], seconds=30) == 1.0
    assert evaluate.crash_rate(lambda o: np.tile([0.0, -1.0], (len(o), 1)), ["Monza"], seconds=30) == 1.0


def test_layer_normalisation_learns_from_16_bit_floats_as_from_32_bit_ones():
    """The built-in one loses a good part of the gradients of its scale and shift with large batches."""
    from f1sim.rl.parallel import _LayerNorm
    torch.manual_seed(0)
    x, pull = torch.randn(8192, 64), torch.rand(8192, 64)
    norm, built_in, grads = _LayerNorm(64), torch.nn.LayerNorm(64), {}
    for name, net, kind in (("exact", norm, torch.float32), ("half", norm, torch.bfloat16), ("plain", built_in, torch.float32)):
        net.zero_grad()
        out = net(x.to(kind))
        assert out.dtype == kind
        out.backward((pull + 0.5).to(kind))
        grads[name] = torch.stack([net.weight.grad, net.bias.grad]).clone()
    assert torch.equal(grads["exact"], grads["plain"]) and list(norm.state_dict()) == list(built_in.state_dict())
    assert (grads["half"] - grads["exact"]).norm() < 0.01 * grads["exact"].norm()


def test_a_fasttd3_driver_stuck_at_full_travel_comes_back():
    from f1sim.rl.parallel import FastTD3
    torch.manual_seed(0)
    agent = FastTD3(3, 2, settings=replace(FastTD3.defaults, rate=1e-2))
    with torch.no_grad():
        agent.actor.net[-1].bias.copy_(torch.tensor([12.0, -12.0]))
    obs = torch.randn(256, 3)
    for _ in range(300):
        agent._teach_actor(obs, obs)
    assert agent._raw_action(obs).abs().max() < agent.FREE + 1.5


def test_a_fasttd3_driver_that_swings_the_steering_calms_down():
    """In the trial of 1 January 2027 it went fully left and right from step to step, because nothing in its loss spoke against it."""
    from f1sim.rl.parallel import FastTD3
    torch.manual_seed(0)
    agent = FastTD3(3, 4, settings=replace(FastTD3.defaults, rate=1e-3))
    obs, later = 4 * torch.randn(256, 3), 4 * torch.randn(256, 3)
    with torch.no_grad():
        agent.actor.net[-1].weight.normal_(std=3.0)      # answers that differ widely from one sight to the next
    for _ in range(300):
        agent._teach_actor(obs, later)
    steering, pedals = (agent._mean_action(obs) - agent._mean_action(later)).abs().mean(0)[:2]
    assert steering < 0.1 and pedals < 0.2      # 0.87 and 0.80 without the price
