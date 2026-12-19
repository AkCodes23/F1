"""Five compounds, water on the road and graining in the race-condition model."""
from dataclasses import replace

import numpy as np
import pytest

from condition_lap import DT, LAP_CSV, spielberg_lap
from f1sim.car.condition import HARD, INTERMEDIATE, MEDIUM, SOFT, WET, Condition, ConditionParams
from f1sim.car.condition_params import COMPOUNDS, GRAIN_GROWTH, PARAM_DTYPE

P = ConditionParams()
GRAINING = replace(P, grain_growth=GRAIN_GROWTH)


def drive(cond, laps, **extra):
    """Repeat the recorded lap. Returns the mean rear grip over the last one."""
    if not LAP_CSV.exists():
        pytest.skip("the real Spielberg lap is not on this computer (tools/fetch_real_laps.py)")
    lap = spielberg_lap()
    for _ in range(laps):
        grip = 0.0
        for i in range(len(lap.speed)):
            out = cond.step(DT, *(channel[i] for channel in lap), crossed_line=i == 0, **extra)
            grip = grip + out.grip_rear / len(lap.speed)
    return grip


def slide(cond, seconds, **extra):
    for _ in range(round(seconds / DT)):
        cond.step(DT, 60, 4e4, 8e4, 0, 0, 0, 0, **extra)


def everything(cond):
    return [a.copy() for a in (*cond.state, *cond.outputs)]


# --- compounds ---------------------------------------------------------------------------------

def test_the_three_slicks_keep_their_numbers():
    assert (SOFT, MEDIUM, HARD, INTERMEDIATE, WET) == (0, 1, 2, 3, 4)
    assert P.ideal_temp[:3] == (96.0, 100.0, 104.0)
    assert P.compound_grip[:3] == (1.015, 1.0, 0.985)
    assert P.wear_rate[:3] == (25 / 15, 1.0, 25 / 40)
    assert P.grain_growth == 0
    assert PARAM_DTYPE["ideal_temp"].shape == (5,)


@pytest.mark.parametrize("kind", [SOFT, MEDIUM, HARD])
@pytest.mark.parametrize("temp", [40.0, 70.0, 100.0, 150.0])
def test_slick_grip_follows_the_formula_from_before_the_new_compounds(kind, temp):
    cond = Condition(1)
    cond.reset(0, compound=kind, tyre_temp=temp)
    error = temp - (96.0, 100.0, 104.0)[kind]
    expected = (1.015, 1.0, 0.985)[kind] * (0.6 + 0.4 / (1 + 3.6e-4 * error**2))
    np.testing.assert_allclose(cond.outputs.grip_rear[0], expected, rtol=1e-14)


def test_treaded_tyres_are_slower_and_wear_faster_on_a_dry_road():
    cond = Condition(3)
    for car, kind in enumerate((MEDIUM, INTERMEDIATE, WET)):
        cond.reset(car, compound=kind)
    medium, inter, wet = drive(cond, 2)
    assert medium - 0.02 > inter > wet + 0.02
    medium, inter, wet = cond.state.wear_rear
    assert inter > 2 * medium and wet > 4 * medium


def test_names_and_numbers_fit_the_same_tyre():
    cond = Condition(2)
    for name, kind in COMPOUNDS.items():
        cond.pit_stop(0, name)
        cond.pit_stop(1, kind)
        assert cond.state.compound[0] == cond.state.compound[1] == kind


def test_each_kind_of_tyre_leaves_the_garage_as_warm_as_allowed():
    cond = Condition(5)
    for kind in range(5):
        cond.pit_stop(kind, kind)
    np.testing.assert_array_equal(cond.state.core_front, [70, 70, 70, 60, P.air_temp])


# --- water -------------------------------------------------------------------------------------

def test_a_dry_road_is_the_default():
    silent, dry = Condition(5), Condition(5)
    for kind in range(5):
        silent.reset(kind, compound=kind)
        dry.reset(kind, compound=kind)
    drive(silent, 1)
    drive(dry, 1, wetness=np.zeros(5))
    for a, b in zip(everything(silent), everything(dry)):
        np.testing.assert_array_equal(a, b)


def test_water_cools_the_tyres_and_slows_their_wear():
    cond = Condition(3)
    cond.reset(slice(None), compound=INTERMEDIATE)
    slide(cond, 200, wetness=np.array([0.0, 0.5, 1.0]))
    for name in ("surface_front", "surface_rear", "core_front", "core_rear", "wear_front", "wear_rear"):
        dry, damp, wet = getattr(cond.state, name)
        assert dry > damp > wet > 0, name


def test_wetness_outside_its_range_is_limited():
    cond = Condition(4)
    slide(cond, 5, wetness=np.array([0.0, -3.0, np.nan, 7.0]))
    heat = cond.state.surface_rear
    assert heat[0] == heat[1] == heat[2] > heat[3]


# --- graining ----------------------------------------------------------------------------------

def test_without_graining_nothing_about_it_matters():
    plain, other = Condition(2), Condition(2, replace(P, grain_grip_loss=0.3, grain_healing=50.0, grain_start=0.0))
    for cond in (plain, other):
        cond.reset(0, tyre_temp=20)
        drive(cond, 1)
    for a, b in zip(everything(plain), everything(other)):
        np.testing.assert_array_equal(a, b)
    assert not plain.state.grain_front.any() and not plain.state.grain_rear.any()


def test_sliding_on_cold_tyres_grains_them_and_costs_grip():
    cond = Condition(2)
    cond.set_params(1, GRAINING)
    cond.reset(slice(None), tyre_temp=40)
    slide(cond, 20)
    assert cond.state.grain_front[0] == 0 and 0.1 < cond.state.grain_front[1] < 1
    assert cond.state.surface_front[0] == cond.state.surface_front[1]
    expected = 1 - P.grain_grip_loss * cond.state.grain_front[1]
    assert cond.outputs.grip_front[1] == pytest.approx(cond.outputs.grip_front[0] * expected)


def test_a_cold_tyre_that_does_not_slide_stays_clean():
    cond = Condition(1, GRAINING)
    cond.reset(0, tyre_temp=20)
    for _ in range(200):
        cond.step(DT, 60, 0, 0, 0, 0, 0, 0)
    assert cond.state.grain_front[0] == 0


def test_graining_cleans_up_once_the_tyre_is_warm():
    cond = Condition(1, GRAINING)
    cond.reset(0, tyre_temp=P.ideal_temp[MEDIUM])
    cond.state.grain_front[0] = cond.state.grain_rear[0] = 0.8
    slide(cond, 120)
    assert 0 <= cond.state.grain_front[0] < 0.5 and 0 <= cond.state.grain_rear[0] < 0.5


def test_softer_tyres_grain_more_at_the_same_distance_from_their_window():
    cond = Condition(3, GRAINING)
    for kind in (SOFT, MEDIUM, HARD):
        cond.reset(kind, compound=kind, tyre_temp=P.ideal_temp[kind] - 60)
    slide(cond, 5)
    soft, medium, hard = cond.state.grain_rear
    assert soft > medium > hard > 0


def test_new_tyres_and_a_new_run_are_clean():
    cond = Condition(2, GRAINING)
    cond.reset(slice(None), tyre_temp=30)
    slide(cond, 20)
    assert np.all(cond.state.grain_rear > 0)
    cond.pit_stop(0, "hard")
    cond.reset(1)
    assert not cond.state.grain_front.any() and not cond.state.grain_rear.any()
    np.testing.assert_array_equal(cond.outputs.grip_front[1], Condition(1).outputs.grip_front[0])


def test_any_input_keeps_graining_between_0_and_1():
    cond, rng = Condition(50, GRAINING), np.random.default_rng(0)
    values = np.array([0, -1, 1e3, 1e9, 1e300, np.inf, np.nan])
    for kind in range(5):
        cond.reset(slice(10 * kind, 10 * kind + 10), compound=kind, tyre_temp=10 * kind)
    for _ in range(300):
        cond.step(10 ** rng.uniform(-6, 2), *rng.choice(values, (7, 50)), wetness=rng.choice(values, 50))
        for grain in (cond.state.grain_front, cond.state.grain_rear):
            assert np.all((grain >= 0) & (grain <= 1))


@pytest.mark.parametrize("bad", [dict(ideal_temp=(96.0, 100.0, 104.0)), dict(grain_width=0), dict(grain_growth=-1),
                                 dict(wet_wear_share=1.5), dict(grain_grip_loss=0.9)])
def test_bad_parameters_are_refused(bad):
    with pytest.raises(ValueError):
        ConditionParams(**bad)
