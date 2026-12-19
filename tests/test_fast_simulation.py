"""Simulating faster must not change anything: same numbers for any number of cars, threads or partial looks."""
import numpy as np
import pytest

from f1sim.rl.env import F1VecEnv
from f1sim.sim import kernel
from f1sim.sim.batch import BatchSim


def brute_force_rays(x, y, heading, near, n, ex, ey, angles, max_range, back, ahead):
    """Every ray against every piece of edge, written independently of the kernel."""
    k = (near + np.arange(-back, ahead)) % n
    u = np.column_stack([np.cos(heading + angles), np.sin(heading + angles)])
    out = np.full(len(angles), max_range)
    for e in range(2):
        a = np.column_stack([ex[e, k] - x, ey[e, k] - y])
        s = np.column_stack([ex[e, (k + 1) % n], ey[e, (k + 1) % n]]) - np.column_stack([ex[e, k], ey[e, k]])
        den = u[:, :1] * s[:, 1] - u[:, 1:] * s[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            along = (a[:, 0] * s[:, 1] - a[:, 1] * s[:, 0]) / den
            where = (a[:, 0] * u[:, 1:] - a[:, 1] * u[:, :1]) / den
        hit = (np.abs(den) > 1e-9) & (where >= 0) & (where <= 1) & (along >= 0)
        out = np.minimum(out, np.where(hit, along, np.inf).min(axis=1))
    return out


@pytest.mark.parametrize("track", ["Monaco", "Suzuka"])
def test_rays_match_brute_force(track):
    from f1sim.sim.batch import RAY_AHEAD, RAY_ANGLES, RAY_BACK, RAY_RANGE_M
    sim, rng = BatchSim([track], 200), np.random.default_rng(0)
    for c in range(200):
        s = rng.uniform(0, sim.tracks[0].length)
        right, left = sim.tracks[0].widths_at(s)
        sim.place(c, s, rng.uniform(-right, left), 30.0, rng.normal(0, 0.5))
    rays = sim.rays()
    for c in range(200):
        expected = brute_force_rays(sim.x[c], sim.y[c], sim.heading[c], sim.near[c], sim._n[0], sim._ex[0], sim._ey[0],
                                    RAY_ANGLES, RAY_RANGE_M, RAY_BACK, RAY_AHEAD)
        assert rays[c] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("car", ["f1", "f1-2025"])
def test_several_threads_give_exactly_the_same_numbers(car, monkeypatch):
    def run(smallest):
        monkeypatch.setattr(kernel, "PARALLEL_FROM", smallest)
        env, rng = F1VecEnv(["Spielberg", "Monaco"], 96, car, 0), np.random.default_rng(1)
        seen = [env.reset()]
        for _ in range(60):
            obs, reward, done, _ = env.step(rng.uniform(-1, 1, (96, 2)))
            seen += [obs, reward, done]
        return seen
    assert all(np.array_equal(a, b) for a, b in zip(run(10**9), run(1), strict=True))


@pytest.mark.parametrize("car", ["f1", "f1-2025"])
def test_looking_again_for_some_cars_only_gives_their_rows(car):
    sim = BatchSim(["Spielberg"], 10, car)
    for c in range(10):
        sim.place(c, 100.0 * c, speed=30.0)
    everyone = sim.observe()
    assert np.array_equal(sim.observe(np.array([2, 7])), everyone[[2, 7]])
