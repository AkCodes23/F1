"""Thermal degradation: grip that heat takes away for good, apart from wear and from the temperature of the moment."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.car.condition import HARD, MEDIUM, SOFT, Condition, ConditionParams

P = ConditionParams()
AGEING = replace(P, ageing_rate=(1e-3, 1e-3, 1e-3, 0.0, 0.0))
STILL = dict(speed=0, friction_front=0, friction_rear=0, brake_front=0, brake_rear=0, engine=0, ers=0)
DT = 0.05


def hold(cond, seconds, temp, **state):
    """Keep every tyre at one temperature, without sliding."""
    s = cond.state
    for _ in range(round(seconds / DT)):
        for part in (s.surface_front, s.surface_rear, s.core_front, s.core_rear):
            part[:] = temp
        cond.step(DT, **STILL)


def test_ageing_is_off_by_default():
    cond = Condition(1)
    hold(cond, 60, 160)
    assert P.ageing_rate == (0.0,) * 5
    assert cond.state.aged_front[0] == cond.state.aged_rear[0] == 0


def test_heat_takes_grip_that_does_not_come_back_when_the_tyre_cools():
    cond = Condition(2)
    cond.set_params(1, AGEING)
    cond.reset(slice(None))
    hold(cond, 300, 130)
    hold(cond, 1, 100)
    fresh, cooked = cond.outputs.grip_rear
    assert cooked < 0.99 * fresh
    assert cond.state.wear_rear[1] == 0  # nothing was worn away


def test_ageing_doubles_for_every_step_of_temperature():
    cond = Condition(2, AGEING)
    one = cond.state.aged_rear
    for car, above in enumerate((0.0, P.ageing_doubling)):
        cond.reset(car, tyre_temp=100 + above)
    cond.step(1e-6, **STILL)  # too short to change the temperature
    assert one[1] == pytest.approx(2 * one[0], rel=1e-3)


def test_loss_never_passes_its_limit():
    cond = Condition(1, AGEING)
    hold(cond, 600, 380)
    cond.state.surface_rear[0] = cond.state.core_rear[0] = 100
    plain = Condition(1)
    plain.reset(0, tyre_temp=100)
    cond.step(1e-6, **STILL)
    share = cond.outputs.grip_rear[0] / plain.outputs.grip_rear[0]
    assert share == pytest.approx(1 - AGEING.ageing_grip_loss, abs=1e-3)


def test_new_tyres_have_not_aged():
    cond = Condition(2, AGEING)
    hold(cond, 60, 130)
    cond.pit_stop(0, HARD)
    cond.reset(1, compound=SOFT)
    assert not cond.state.aged_front.any() and not cond.state.aged_rear.any()


@pytest.mark.parametrize("bad", [dict(ageing_doubling=0), dict(ageing_grip_loss=1.2), dict(ageing_rate=(1.0, 1.0))])
def test_bad_numbers_are_refused(bad):
    with pytest.raises(ValueError):
        ConditionParams(**bad)


def test_any_input_keeps_ageing_finite():
    cond, rng = Condition(50, AGEING), np.random.default_rng(0)
    values = np.array([0, -1, 1e9, np.inf, np.nan])
    for _ in range(200):
        cond.step(10 ** rng.uniform(-6, 2), *rng.choice(values, (7, 50)))
    for aged in (cond.state.aged_front, cond.state.aged_rear):
        assert np.all(np.isfinite(aged) & (aged >= 0))
    assert np.all(cond.outputs.grip_rear > 0)
