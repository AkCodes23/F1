"""The simple car must keep behaving exactly as it did when the existing drivers were trained on it.

The numbers were recorded on 2026-12-19, before the dynamic car was added. If one of these fails,
earlier checkpoints and the algorithm comparison no longer describe the same car. Other CPUs and maths
libraries round the last digits differently (about 1e-9 s on Linux), so a lap may differ by up to 1 microsecond.
"""
import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.drivers import CentrelineDriver

LAPS = {'Spielberg': 80.65980218629173, 'Suzuka': 113.86254223236578}
ENVIRONMENT = [
    473.739682, -6.063099, 199.117174, 623.668221, 25.160672, 1591.58538,
    701.669697, 806.637955, 247.232568, 310.071598, 481.492081, 654.819735,
    842.78705, 619.103271, 395.677729, 279.153868, 229.438819, -84.63224,
    -91.41223, -103.357197, -114.732328, -104.831317, -75.85381, -47.631957,
    -15.410273, 21.195921, 56.915678, 4.907274, -8.163461, 26.0,
]


def scripted_lap(track: str) -> float:
    sim = BatchSim([track], 1, "f1")
    driver = CentrelineDriver(sim)
    while sim.laps[0] < 2:
        sim.step(driver.act())
    return float(sim.last_lap[0])


def env_summary() -> np.ndarray:
    from f1sim.rl.env import F1VecEnv
    env = F1VecEnv(["Monza", "Suzuka"], 8, car="f1", seed=0)
    rng, total = np.random.default_rng(1), np.zeros(30)
    env.reset()
    for _ in range(200):
        obs, reward, done, _ = env.step(rng.uniform([-0.3, -0.2], [0.3, 1.0], (8, 2)))
        total += [*obs.astype(np.float64).sum(axis=0), reward.sum(), done.sum()]
    return total


@pytest.mark.parametrize("track", sorted(LAPS))
def test_scripted_lap_time_is_unchanged(track):
    assert scripted_lap(track) == pytest.approx(LAPS[track], abs=1e-6)


def test_environment_is_unchanged():
    pytest.importorskip("stable_baselines3")
    assert env_summary() == pytest.approx(np.array(ENVIRONMENT), abs=1e-3)
