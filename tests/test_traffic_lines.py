"""Lines for two cars side by side: each half of the road has its own."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.race.paths import LEFT, LINE, RIGHT, paths_for


@pytest.mark.parametrize("name", ["Spielberg", "Monaco"])
def test_left_and_right_paths_leave_room_for_two_cars(name):
    paths = paths_for(name, CARS["f1-2025"])
    s = np.arange(0.0, paths.length, 5.0)
    left, right = paths.lateral(LEFT, s), paths.lateral(RIGHT, s)
    assert (left - right).min() > 2.2  # cars are 2.0 m wide


def test_paths_are_slower_than_the_racing_line_and_less_grip_is_slower_still():
    paths = paths_for("Spielberg", CARS["f1-2025"])
    lap = lambda path, level: np.sum(1 / paths.plans[level][path].speed) * 2
    assert lap(LINE, 0) < lap(LEFT, 0) and lap(LINE, 0) < lap(RIGHT, 0)
    assert lap(LINE, 0) < lap(LINE, 1) < lap(LINE, 2)
    top = [paths.plans[level][LINE].speed.max() for level in (0, 2)]
    assert top[1] > 0.95 * top[0]  # less grip costs corners, not the straight
