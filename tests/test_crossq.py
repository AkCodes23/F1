"""CrossQ with weight normalisation: weights must not grow, and normalising must not change the driver."""
import numpy as np
import pytest
import torch

pytest.importorskip("sb3_contrib")

from f1sim.rl.algorithms import build, model_class
from f1sim.rl.crossq import normalised_pairs, normalise
from f1sim.rl.env import F1VecEnv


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
