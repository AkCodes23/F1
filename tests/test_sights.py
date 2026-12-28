"""What a racing driver sees is about as large for other cars as for the road, or a network hears nothing but them."""
import numpy as np

from f1sim.race.sights import FADE_M, SIGHT_M, sized
from f1sim.rl.racing_env import RacingVecEnv


def car(ahead, left=0.0, faster=0.0, sideways=0.0):
    return np.array([[[ahead, left, faster, sideways, 1.0]]])


def test_a_car_counts_less_the_further_it_is_and_fades_to_nothing():
    near, far, edge = (np.abs(sized(car(d, 20.0, 5.0, 5.0))[..., :4]).sum() for d in (5.0, 60.0, SIGHT_M))
    assert near > 2 * far > 0 and edge < 0.02
    assert np.allclose(sized(np.zeros((1, 1, 5))), 0)


def test_the_car_beside_is_seen_on_its_side():
    assert sized(car(0.0, 2.5))[0, 0, 1] == -sized(car(0.0, -2.5))[0, 0, 1] > 0.15
    assert sized(car(FADE_M, 0.0))[0, 0, 0] > 0 > sized(car(-FADE_M, 0.0))[0, 0, 0]


def test_nothing_about_other_cars_drowns_the_road():
    env = RacingVecEnv(["Spielberg"], 32, seed=0)
    seen, drive, rng, rows = env.reset(), env.teacher(), np.random.default_rng(0), []
    for _ in range(400):
        rows.append(seen)
        seen, *_ = env.step(np.clip(drive() + rng.normal(0, 0.1, (32, 2)), -1, 1))
    spread = np.concatenate(rows)[:, -26:].std(axis=0)
    spread[4:20:5] = 0  # whether a car is there is 0 or 1
    assert spread.max() < 0.5 and np.abs(rows).max() <= 5.0


def test_whether_a_car_is_there_stays_a_plain_yes_or_no():
    assert sized(car(100.0))[0, 0, 4] == 1.0 and sized(np.zeros((1, 1, 5)))[0, 0, 4] == 0.0
