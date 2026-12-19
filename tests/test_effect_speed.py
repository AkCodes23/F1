"""The compiled loops of the effects: same numbers for any number of threads, and no effect that slows everything down."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from f1sim.sim import kernel
from f1sim.sim.batch import BatchSim
from f1sim.sim.full import all_effects
from f1sim.sim.weather import (DAMP_MM, HALF_LANES, MARBLE_LANES, MARBLE_PASS, PUSH_PASS, RUBBER_PASS, SWEPT, Weather,
                               drive_over)

# Before the loops were compiled, a step with all effects took about 4 times as long with 64 cars and 5 times with one. Now it
# is about 1.5 times; the limit leaves room for a busy computer.
MOST_TIME = 2.2


def load_tool():
    path = Path(__file__).resolve().parents[1] / "tools" / "measure_effects.py"
    spec = importlib.util.spec_from_file_location("measure_effects", path)
    tool = sys.modules["measure_effects"] = importlib.util.module_from_spec(spec)  # its dataclass looks itself up there
    spec.loader.exec_module(tool)
    return tool


def test_several_threads_give_exactly_the_same_numbers_with_every_effect(monkeypatch):
    def run(smallest):
        monkeypatch.setattr(kernel, "PARALLEL_FROM", smallest)
        sim = BatchSim(["Spielberg", "Monaco"], 50, "f1-2025", wearing=True,
                       effects=all_effects(Weather(rain=5.0, water=0.2, gusts=2.0, wind=3.0, rubber=0.5)))
        rng, seen = np.random.default_rng(0), []
        for c in range(sim.n_cars):
            sim.place(c, 80.0 * c, speed=40.0)
        for _ in range(80):
            sim.step(rng.uniform(-0.3, 0.6, (sim.n_cars, 2)))
            seen += [sim.x.copy(), sim.force.copy(), sim.condition.state.surface_rear.copy()]
        return seen
    assert all(np.array_equal(a, b) for a, b in zip(run(10**9), run(1), strict=True))


def test_cars_that_share_a_patch_change_it_as_numpy_counts_them():
    rng, n = np.random.default_rng(2), 30
    bare, water, marbles = (rng.uniform(0, high, (2, 3, 2 * HALF_LANES)) for high in (1.0, 2 * DAMP_MM, 1.0))
    track, cell = rng.integers(0, 2, n), rng.integers(0, 3, n)
    lanes = np.sort(rng.integers(0, 2 * HALF_LANES, (n, 2)), axis=1)
    expected = [a.copy() for a in (bare, water, marbles)]
    k, i = track[:, None], cell[:, None]
    dry = water[k, i, lanes] < DAMP_MM
    for field, factor in zip(expected, (1 - RUBBER_PASS * dry, 1 - PUSH_PASS, 1 - SWEPT)):
        np.multiply.at(field, (k, i, lanes), factor)
    away = np.arange(*MARBLE_LANES)
    beside = np.concatenate([lanes[:, :1] - away, lanes[:, 1:] + away], axis=1)
    inside = (beside >= 0) & (beside < 2 * HALF_LANES)
    at = k, i, np.clip(beside, 0, 2 * HALF_LANES - 1)
    np.add.at(expected[2], at, MARBLE_PASS * inside * dry.any(axis=1)[:, None] * (1 - expected[2][at]))

    drive_over(bare, water, marbles, np.full(n, -1), track, cell, lanes, np.full(n, 50.0), np.zeros(n, dtype=bool), False)

    for got, want in zip((bare, water, marbles), expected):
        np.testing.assert_allclose(got, np.minimum(want, 1.0), rtol=1e-12)


@pytest.mark.parametrize("cars", [1, 64])
def test_all_effects_together_do_not_slow_the_simulation_much(cars):
    tool = load_tool()
    cases = tool.measure(cars, [tool.ALL], rounds=7)
    assert min(cases[tool.ALL].step) < MOST_TIME * min(cases[tool.NONE].step)
