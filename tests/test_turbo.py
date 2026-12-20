"""The turbo's delay is there, and small with an MGU-H (sim/turbo.py)."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import COND
from f1sim.sim.expert import ExpertDriver
from f1sim.sim.turbo import Turbo, TurboParams


def power_after(off_s, params=TurboParams(), steps=20):
    """Power factor in each step of full throttle that follows `off_s` without."""
    turbo = Turbo(params)
    sim = BatchSim(["Monza"], 1, "f1-2025", effects=[turbo])
    for _ in range(int(off_s / sim.dt)):
        turbo.before(sim, sim.cond.copy(), np.array([[0.0, -1.0]]))
    seen = []
    for _ in range(steps):
        cond = sim.cond.copy()
        turbo.before(sim, cond, np.array([[0.0, 1.0]]))
        seen.append(cond[0, COND["power"]])
    return np.array(seen)


def test_full_throttle_all_the_time_loses_nothing():
    assert (power_after(0.0) == 1).all()


def test_power_comes_back_within_a_second_and_the_longer_off_the_more_is_missing():
    short, long = power_after(0.3), power_after(4.0)
    assert long[0] < short[0] < 1 and (np.diff(long) > 0).all() and long[-1] > 0.999
    assert long[0] > 0.95  # the MGU-H hides nearly all of it


def test_without_an_mgu_h_the_delay_is_plain():
    assert power_after(4.0, replace(TurboParams(), held=0.0))[0] < 0.75


def lap(effects):
    sim = BatchSim(["Spielberg"], 1, "f1-2025", effects=effects)
    driver = ExpertDriver(sim, margin=0.88)
    while sim.laps[0] < 2:
        sim.step(driver.act())
        assert not sim.off[0]
    return float(sim.last_lap[0])


def test_a_lap_hardly_notices():
    assert 0 < lap([Turbo()]) - lap([]) < 0.05


@pytest.mark.parametrize("bad", [{"held": 1.2}, {"answers_s": 0}, {"slows_s": float("nan")}, {"engine_share": -1}])
def test_impossible_numbers_are_refused(bad):
    with pytest.raises(ValueError):
        TurboParams(**bad)
