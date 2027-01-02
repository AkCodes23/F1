from pathlib import Path

import numpy as np

from f1sim.car.params import CARS
from f1sim.race.cockpit import SEEN
from f1sim.rl.driver import keep_twin, read_driver
from f1sim.rl.mirror import Mirror


def test_a_driver_asked_twice_does_the_mean_and_is_as_good_on_both_sides(tmp_path: Path):
    car, rng = CARS["f1-2025-calibrated"], np.random.default_rng(0)
    turn = Mirror(car, tuple(SEEN))
    path = tmp_path / "d.npz"
    np.savez(path, **{"000_linear_0": rng.normal(0, 0.05, (turn.size, 4)).astype(np.float32), "000_linear_1": np.full(4, 0.1, np.float32), "001_tanh_0": np.zeros(1)})
    once, twice, obs = read_driver(path), read_driver(keep_twin(path, car, tuple(SEEN))), rng.normal(0, 1, (50, turn.size)).astype(np.float32)
    np.testing.assert_allclose(twice(obs), (once(obs) + turn.done(once(turn.seen(obs)))) / 2, atol=1e-6)
    np.testing.assert_allclose(twice(turn.seen(obs)), turn.done(twice(obs)), atol=1e-6)
    assert np.abs(twice(obs) - once(obs)).max() > 0.1
    np.testing.assert_array_equal(read_driver(path)(obs), once(obs))
