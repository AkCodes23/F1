"""Engine temperature and tyre pressure (sim/cooling.py, sim/pressure.py)."""
import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.cooling import Cooling, CoolingParams
from f1sim.sim.dynamics import COND, FORCE, NEUTRAL
from f1sim.sim.pressure import Pressures, PressureParams
from f1sim.sim.weather import Sky, Weather


def settled(speed, share=0.7, effects=(), drag=1.0, seconds=600):
    """Coolant after a long run at one speed and one share of full power."""
    cooling = Cooling()
    sim = BatchSim(["Spielberg"], 1, "f1-2025", wearing=True, effects=[*effects, cooling])
    sim.v[0], sim.force[0, FORCE["engine_w"]] = speed, share * sim.car.power
    cond = NEUTRAL[None].copy()
    cond[0, COND["drag"]] = drag
    for _ in range(int(seconds / sim.dt)):
        cooling.before(sim, cond.copy(), np.zeros((1, 2)))
        cooling.after(sim, np.zeros((1, 2)), np.ones(1, dtype=bool))
    felt = cond.copy()
    cooling.before(sim, felt, np.zeros((1, 2)))
    return cooling.coolant[0], felt[0, COND["power"]]


def test_a_normal_racing_speed_keeps_the_engine_in_its_range_at_full_power():
    coolant, power = settled(60.0)
    assert 105 < coolant < 130 and power == 1.0


def test_slow_running_hot_air_and_a_car_ahead_all_make_it_hotter():
    usual = settled(60.0)[0]
    assert settled(35.0)[0] > usual + 5
    assert settled(60.0, effects=[Sky(Weather(air_temp=40.0))])[0] > usual + 10
    assert settled(60.0, drag=0.7)[0] > usual + 3  # in the slipstream there is less air for the radiators


def test_an_overheated_engine_loses_power_but_never_all_of_it():
    coolant, power = settled(15.0, share=1.0)
    assert coolant > CoolingParams().limit and CoolingParams().least_power <= power < 1


def test_a_small_bodywork_opening_costs_cooling_and_saves_drag():
    cooling = Cooling()
    sim = BatchSim(["Monza"], 2, "f1-2025", wearing=True, effects=[cooling])
    cooling.fit(1, opening=-1.0)
    cond = np.tile(NEUTRAL, (2, 1))
    cooling.before(sim, cond, np.zeros((2, 2)))
    assert cond[0, COND["drag"]] == 1.0 and cond[1, COND["drag"]] < 1.0
    sim.v[:], sim.force[:, FORCE["engine_w"]] = 60.0, 0.7 * sim.car.power
    for _ in range(2000):
        cooling.after(sim, np.zeros((2, 2)), np.ones(2, dtype=bool))
    assert cooling.coolant[1] > cooling.coolant[0] + 3


def pressures(**fit):
    effect = Pressures()
    sim = BatchSim(["Spielberg"], 1, "f1-2025", wearing=True, effects=[effect])
    if fit:
        effect.fit(0, **fit)
    s = sim.condition.state
    s.core_front[0] = s.core_rear[0] = PressureParams().hot_temp
    cond = NEUTRAL[None].copy()
    effect.before(sim, cond, np.zeros((1, 2)))
    return effect, sim, cond[0]


def test_the_standard_pressure_changes_nothing_and_a_wrong_one_costs_grip():
    assert pressures()[2][COND["grip_front"]] == pytest.approx(1.0)
    assert pressures(front=2.0)[2][COND["grip_front"]] < 1 and pressures(front=2.0)[2][COND["grip_rear"]] == pytest.approx(1.0)


def test_pressure_rises_with_temperature_as_a_gas_does():
    effect, sim, _ = pressures()
    hot = effect.psi[0, 0]
    sim.condition.state.core_front[0] = PressureParams().hot_temp - 30
    effect.before(sim, NEUTRAL[None].copy(), np.zeros((1, 2)))
    expected = (hot + 14.7) * (273.15 + PressureParams().hot_temp - 30) / (273.15 + PressureParams().hot_temp) - 14.7
    assert effect.psi[0, 0] == pytest.approx(expected, abs=0.01)


def test_a_puncture_empties_one_tyre_and_takes_the_grip_of_that_axle():
    effect, sim, _ = pressures()
    sim.condition.state.tyre_distance[0] = 5000.0
    effect.before(sim, NEUTRAL[None].copy(), np.zeros((1, 2)))
    effect.puncture(0, wheel=2, seconds=5.0)
    for _ in range(int(20 / sim.dt)):
        effect.after(sim, np.zeros((1, 2)), np.ones(1, dtype=bool))
    cond = NEUTRAL[None].copy()
    effect.before(sim, cond, np.zeros((1, 2)))
    assert effect.psi[0, 2] < 2 and effect.psi[0, 3] > 15
    assert cond[0, COND["grip_rear"]] < 0.8 and cond[0, COND["grip_front"]] == pytest.approx(1.0)
    assert cond[0, COND["drag"]] > 1
    sim.condition.pit_stop(0, 1)
    sim.condition.state.tyre_distance[0] = 0.0
    effect.before(sim, NEUTRAL[None].copy(), np.zeros((1, 2)))
    assert effect.psi[0, 2] > 15


@pytest.mark.parametrize("make", [lambda: CoolingParams(heat_share=-1), lambda: CoolingParams(limit=np.nan), lambda: CoolingParams(still=0.0),
                                  lambda: CoolingParams(dirty_air_temp=-1), lambda: CoolingParams(dirty_air_temp=120),
                                  lambda: PressureParams(hot_front=0), lambda: PressureParams(hot_rear=4.0), lambda: PressureParams(width=-1)])
def test_impossible_numbers_are_refused(make):
    with pytest.raises(ValueError):
        make()


def test_dirty_air_intake_heating_raises_coolant_in_slipstream():
    def run_hot(dirty_air_temp, drag):
        cooling = Cooling(CoolingParams(dirty_air_temp=dirty_air_temp))
        sim = BatchSim(["Spielberg"], 1, "f1-2025", wearing=True, effects=[Sky(Weather(air_temp=35.0)), cooling])
        sim.v[0], sim.force[0, FORCE["engine_w"]] = 60.0, 0.7 * sim.car.power
        cond = NEUTRAL[None].copy()
        cond[0, COND["drag"]] = drag
        for _ in range(int(600 / sim.dt)):
            cooling.before(sim, cond.copy(), np.zeros((1, 2)))
            cooling.after(sim, np.zeros((1, 2)), np.ones(1, dtype=bool))
        felt = cond.copy()
        cooling.before(sim, felt, np.zeros((1, 2)))
        return cooling.coolant[0], felt[0, COND["power"]]

    base_t, _ = run_hot(0.0, 0.8)
    hot_t, hot_power = run_hot(35.0, 0.8)
    clean_t, _ = run_hot(35.0, 1.0)
    assert hot_t > base_t + 5.0
    assert hot_t > clean_t + 5.0
    assert hot_power < 1.0


def test_thin_air_cools_the_engine_less_and_only_where_it_is_asked_for():
    def coolant(thin, altitude):
        cooling = Cooling(CoolingParams(thin_air=thin))
        sim = BatchSim(["MexicoCity"], 1, "f1-2025-calibrated", wearing=True, effects=[Sky(Weather(altitude=altitude)), cooling])
        sim.v[0], sim.force[0, FORCE["engine_w"]] = 60.0, 0.7 * sim.car.power
        for _ in range(6000):
            cooling.after(sim, np.zeros((1, 2)), np.ones(1, dtype=bool))
        return cooling.coolant[0] - 25.0

    assert coolant(False, 2200.0) == coolant(False, 0.0)
    assert coolant(True, 2200.0) / coolant(True, 0.0) == pytest.approx(np.exp(2200 / 8400) ** 0.8, rel=0.05)


def test_thin_air_needs_a_sky():
    with pytest.raises(ValueError, match="Sky"):
        BatchSim(["Monza"], 1, "f1-2025-calibrated", wearing=True, effects=[Cooling(CoolingParams(thin_air=True))])
