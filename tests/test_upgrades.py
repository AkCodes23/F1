"""The learner upgrades: off by default and bit-identical then; when on, the same kinds for every algorithm."""
import json
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from stable_baselines3.common.buffers import NStepReplayBuffer

from f1sim.rl import evaluate, train
from f1sim.rl.algorithms import build
from f1sim.rl.driver import keep_driver, read_driver
from f1sim.rl.env import F1VecEnv
from f1sim.rl.parallel import AGENTS, Settings
from f1sim.rl.replay import Replay
from f1sim.rl.upgrades import N_STEP, RunningNorm, track_inputs


def _filled(n_step: int, rewards, terminated, truncated) -> Replay:
    replay = Replay(10, 1, 1, 1, "cpu", gamma=0.5, n_step=n_step)
    for k, (r, te, tr) in enumerate(zip(rewards, terminated, truncated)):
        replay.add(torch.full((1, 1), float(k)), torch.zeros(1, 1), torch.tensor([float(r)]),
                   torch.full((1, 1), float(k + 1)), torch.tensor([float(te)]), torch.tensor([float(tr)]))
    return replay


def _by_start(replay: Replay) -> dict:
    obs, _, reward, next_obs, discount = replay.sample(2000)
    return {int(o): (float(r), int(n), float(d)) for o, r, n, d in zip(obs[:, 0], reward, next_obs[:, 0], discount)}


def test_three_step_returns_add_discounted_rewards_and_stop_where_an_episode_ends():
    # arrange: an episode ends by a crash after step 2 and by the time limit after step 4
    replay = _filled(3, [1, 2, 4, 8, 16, 32, 64], [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0])
    # act
    found = _by_start(replay)
    # assert: (reward, the step whose next state is valued, its discount)
    assert found[0] == (1 + 0.5 * 2 + 0.25 * 4, 3, 0.0)        # crash at the third step: no value after it
    assert found[1] == (2 + 0.5 * 4, 3, 0.0)
    assert found[3] == (8 + 0.5 * 16, 5, 0.25)                 # time limit: valued, but nothing of the next episode
    assert found[2] == (4, 3, 0.0)
    assert set(found) == {0, 1, 2, 3, 4}                       # the two newest steps wait for their followers


def test_one_step_sampling_is_what_it_was_before_the_upgrades():
    # arrange
    replay = _filled(1, range(7), [0, 0, 1, 0, 0, 0, 0], [0] * 7)
    # act
    torch.manual_seed(3)
    obs, _, reward, _, discount = replay.sample(50)
    torch.manual_seed(3)
    i = torch.randint(replay.filled, (50,)), torch.randint(replay.cars, (50,))
    # assert
    assert torch.equal(obs, replay.obs[i]) and torch.equal(reward, replay.reward[i])
    assert torch.equal(discount, 0.5 * (1 - replay.terminated[i]))


def test_running_normalisation_matches_the_mean_and_spread_of_all_inputs():
    # arrange
    norm, data = RunningNorm(F1VecEnv(["Spielberg"], 1).observation_space), torch.randn(3, 500, 28) * 3 + 2
    # act
    for chunk in data:
        norm.track(chunk)
    # assert
    whole = data.reshape(-1, 28)
    assert norm.running_mean == pytest.approx(whole.mean(0), abs=1e-3)
    assert norm.running_var == pytest.approx(whole.var(0, correction=0), rel=1e-3)
    assert norm(whole).mean(0).abs().max() < 1e-3


def _layer_norms(net) -> int:
    return sum(isinstance(m, torch.nn.LayerNorm) for m in net.modules())


@pytest.mark.parametrize("algo", ["sac", "tqc"])
def test_upgraded_off_policy_learners_normalise_inputs_and_critics_and_look_three_steps_ahead(algo):
    # arrange
    env = F1VecEnv(["Spielberg"], 4)
    # act
    plain, upgraded = (build(algo, env, 0, float, "cpu", upgraded=u) for u in (False, True))
    # assert
    assert _layer_norms(plain.policy) == 0 and isinstance(plain.replay_buffer, type(plain.replay_buffer))
    assert not isinstance(plain.replay_buffer, NStepReplayBuffer)
    assert _layer_norms(upgraded.critic) == _layer_norms(upgraded.critic_target) == 2 * 2
    assert _layer_norms(upgraded.actor) == 0
    assert isinstance(upgraded.replay_buffer, NStepReplayBuffer) and upgraded.replay_buffer.n_steps == 3
    assert isinstance(upgraded.actor.features_extractor, RunningNorm)
    critic_ids = {id(p) for p in upgraded.critic.parameters()}
    assert critic_ids <= {id(p) for group in upgraded.critic.optimizer.param_groups for p in group["params"]}


@pytest.mark.parametrize("algo", ["ppo", "apprentice"])
def test_upgraded_on_policy_learners_normalise_their_inputs(algo):
    env = F1VecEnv(["Spielberg"], 4)
    model = build(algo, env, 0, float, "cpu", upgraded=True)
    assert isinstance(model.policy.features_extractor, RunningNorm) and _layer_norms(model.policy) == 0


def test_inputs_are_tracked_by_every_normaliser_of_a_model_targets_included():
    model = build("sac", F1VecEnv(["Spielberg"], 4), 0, float, "cpu", upgraded=True)
    track_inputs(model.policy, np.full((4, 28), 2.0, dtype=np.float32))
    norms = [m for m in model.policy.modules() if isinstance(m, RunningNorm)]
    assert len(norms) == 3 and all(n.running_mean[0] > 1.9 for n in norms)


def test_upgraded_fasttd3_has_the_networks_of_flashsac_and_both_look_three_steps_ahead(tmp_path):
    env = F1VecEnv(["Spielberg"], 4)
    td3, flash = (build(a, env, 0, float, "cpu", upgraded=True) for a in ("fasttd3", "flashsac"))
    assert type(td3.critic) is type(flash.critic) and type(td3.actor) is type(flash.actor)
    assert td3.settings.n_step == flash.settings.n_step == 3
    obs = np.random.default_rng(0).normal(size=(50, *env.observation_space.shape)).astype(np.float32)
    for driver in (td3, build("fasttd3", env, 0, float, "cpu")):      # both kinds are read again as what they are
        driver.save(tmp_path / "best.zip")
        assert type(driver).load(tmp_path / "best.zip").predict(obs)[0] == pytest.approx(driver.predict(obs)[0], abs=1e-6)
        assert keep_driver(driver, tmp_path / "driver.npz") and read_driver(tmp_path / "driver.npz")(obs) == pytest.approx(driver.predict(obs)[0], abs=1e-4)


def test_settings_refuse_a_return_longer_than_the_memory():
    with pytest.raises(ValueError):
        Settings(n_step=0)
    with pytest.raises(ValueError):
        Settings(buffer_steps=3, n_step=3)


def test_crossq_scales_its_inputs_and_looks_three_steps_ahead():
    model = build("crossq", F1VecEnv(["Spielberg"], 4), 0, float, "cpu", upgraded=True, gamma=0.995)
    assert isinstance(model.actor.features_extractor, RunningNorm) and model.replay_buffer.n_steps == N_STEP
    assert model.replay_buffer.gamma == 0.995


@pytest.mark.parametrize("name", sorted(AGENTS))
def test_upgraded_parallel_learners_still_solve_a_one_step_task(name):
    torch.manual_seed(0)
    rng, cls = np.random.default_rng(0), AGENTS[name]
    settings = replace(cls.defaults, cars=64, batch=256, buffer_steps=200, rate=1e-3, n_step=3, normalised=name == "fasttd3")
    agent = cls(2, 2, settings=settings)
    for _ in range(500):
        obs = rng.uniform(-0.8, 0.8, (64, 2)).astype(np.float32)
        action = agent.explore(obs)
        agent.observe(obs, action, 1 - 2 * np.abs(action - obs).sum(axis=1), obs, np.ones(64), np.zeros(64))
        agent.learn(0.0)
    obs = rng.uniform(-0.7, 0.7, (200, 2)).astype(np.float32)
    assert np.abs(agent.predict(obs)[0] - obs).mean() < 0.15


@pytest.mark.parametrize("algo", ["ppo", "sac", "tqc", "crossq", "apprentice", "fasttd3", "flashsac"])
def test_every_upgraded_algorithm_trains_saves_and_drives(algo, tmp_path, monkeypatch):
    # arrange
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["f1sim-train", "--algo", algo, "--minutes", "0.03", "--evaluations", "1",
                                     "--threads", "2", "--name", "run", "--device", "cpu", "--upgraded", "--cars", "16"])
    # act
    train.main()
    # assert
    run = tmp_path / "runs" / "run"
    assert json.loads((run / "config.json").read_text())["upgraded"]
    act = evaluate.load_policy(run / "latest.zip")
    obs = np.random.default_rng(0).normal(size=(3, 28)).astype(np.float32)
    assert act(obs).shape == (3, 2) and np.abs(act(obs)).max() <= 1
