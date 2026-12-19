"""Lines for two cars side by side: each half of the road has its own."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.race.paths import LEFT, LINE, RIGHT, WET_LEVELS, paths_for
from f1sim.sim.expert import plan_for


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


def test_the_fast_line_changes_the_racing_line_only_and_works_at_every_grip_level():
    usual, fast = (paths_for("Spielberg", CARS["f1-2025"], WET_LEVELS, fast=f) for f in (False, True))
    seconds = lambda plan: np.sum(1 / plan.speed) * plan.line.length / len(plan.speed)
    for level in range(len(WET_LEVELS)):
        a, b = usual.plans[level], fast.plans[level]
        assert np.isfinite(b[LINE].speed).all() and b[LINE].speed.min() > 3
        assert seconds(b[LINE]) < seconds(a[LINE])
        for side in (LEFT, RIGHT):
            assert np.array_equal(a[side].speed, b[side].speed) and np.array_equal(a[side].line.points, b[side].line.points)
    assert not np.array_equal(usual.lateral(LINE, usual._s), fast.lateral(LINE, usual._s))


def test_without_asking_the_paths_have_the_usual_line():
    plans = paths_for("Spielberg", CARS["f1-2025"]).plans
    assert all(level[LINE].line is plan_for("Spielberg", CARS["f1-2025"]).line for level in plans)
