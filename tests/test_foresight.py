"""Drivers who remember which corners cost the tyres grip: race/foresight.py."""
import numpy as np
import pytest

from f1sim.race.foresight import FORGETS, MOST_LOST, USUAL, Foresight

STARTS, LAP = np.array([100.0, 600.0]), 1000.0


def lap(memory, felt, fresh=False):
    """One car round the lap; `felt(s)`: the grip it feels at s."""
    for s in np.arange(0.0, LAP, 5.0):
        memory.update(np.array([s]), np.array([felt(s)]), np.array([fresh]))


def share(memory, s, v=50.0, felt=1.0):
    return memory.share(np.array([s]), np.array([v]), np.array([felt]))[0]


def fades(least):
    return lambda s: least + (1 - least) * abs(s - 700.0) / 100.0 if 600 < s < 800 else 1.0


def test_a_corner_that_cost_grip_is_braked_for_with_less_a_lap_later():
    memory = Foresight(1, STARTS, LAP)
    lap(memory, lambda s: 1.0)
    assert share(memory, 550.0) == 1.0
    lap(memory, fades(0.92))
    memory.update(np.array([5.0]), np.array([1.0]), np.array([False]))
    memory.update(np.array([105.0]), np.array([1.0]), np.array([False]))
    assert memory.lost[0, 1] == pytest.approx(0.08, abs=0.005)
    assert share(memory, 550.0) == pytest.approx(0.92 + USUAL, abs=0.005)
    assert share(memory, 450.0) == 1.0      # too early to think of it


def test_new_tyres_and_a_puncture_are_not_remembered():
    memory = Foresight(1, STARTS, LAP)
    lap(memory, fades(0.92)); lap(memory, fades(0.92), fresh=True)
    assert (memory.lost == 0).all()
    lap(memory, fades(1 - MOST_LOST - 0.1)); lap(memory, lambda s: 1.0)
    assert memory.lost[0, 1] == 0.0


def test_a_corner_that_costs_nothing_any_more_is_forgotten():
    memory = Foresight(1, STARTS, LAP)
    lap(memory, fades(0.92)); lap(memory, lambda s: 1.0); lap(memory, lambda s: 1.0)
    assert memory.lost[0, 1] == pytest.approx(0.08 * (1 - FORGETS), abs=0.005)
    assert USUAL < memory.lost[0, 1]
