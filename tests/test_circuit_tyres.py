"""The 2025 tyres of the circuit in races of the corrected car, and a pit wall that knows them."""
import numpy as np
import pytest

from f1sim.car.compounds import CIRCUITS, for_circuit
from f1sim.car.condition_params import ConditionParams
from f1sim.car.race_car import CORRECTED
from f1sim.race.full_race import full_race
from f1sim.race.strategy import PACES, best_plan
from f1sim.race.tyre_plans import PLANS, stint_model
from f1sim.sim.full import all_effects
from f1sim.sim.tyres import CircuitTyres
from f1sim.sim.weather import Weather

RUBBER = ("compound_grip", "ideal_temp", "wear_rate", "grain_rate", "ageing_rate", "ageing_doubling", "grain_growth", "grain_start", "wear_energy")


def test_the_corrected_car_races_on_the_tyres_brought_to_the_circuit():
    race = full_race("Sakhir", 2, 3, CORRECTED, Weather(air_temp=18, road_temp=24))
    wanted = for_circuit("Sakhir", ConditionParams())
    for params in race.sim.condition.car_params:
        assert all(getattr(params, name) == getattr(wanted, name) for name in RUBBER)
        assert (params.air_temp, params.road_temp) == (18, 24)


def test_an_engine_mode_does_not_bring_the_old_tyres_back():
    from f1sim.sim.power_unit import PowerUnit
    race = full_race("Sakhir", 2, 3, CORRECTED)
    unit = next(e for e in race.sim.effects if isinstance(e, PowerUnit))
    unit.set_mode(0, engine="push")
    race.step(np.tile([0.0, 1.0], (2, 1)))
    assert race.sim.condition.car_params[0].ageing_rate == for_circuit("Sakhir").ageing_rate


def test_trained_models_keep_the_tyres_they_learned_on():
    race = full_race("Sakhir", 2, 3, "f1-2025")
    assert race.sim.condition.car_params[0].ageing_rate == ConditionParams().ageing_rate
    assert race.pits.model.paces == PACES
    assert not any(isinstance(e, CircuitTyres) for e in all_effects())


def test_the_tyres_need_a_simulation_with_wear():
    from f1sim.sim.batch import BatchSim
    with pytest.raises(ValueError, match="wearing"):
        BatchSim(["Monza"], 1, CORRECTED, effects=[CircuitTyres()])


def test_every_circuit_with_known_tyres_has_a_plan_of_a_real_stint():
    assert set(PLANS) == set(CIRCUITS)
    for name in CIRCUITS:
        soft, medium, hard = stint_model(name, base=80.0).paces[:3]
        assert medium.offset == 0 and soft.offset <= 0 <= hard.offset
        assert all(0 <= pace.wear < 0.3 and 5 <= pace.life <= 70 for pace in (soft, medium, hard))
        assert stint_model(name, base=80.0).paces[3:] == PACES[3:]


def test_the_pit_wall_of_the_corrected_car_uses_the_plan_of_the_circuit():
    race = full_race("Catalunya", 2, 3, CORRECTED)
    assert race.pits.model.paces == stint_model("Catalunya", base=race.pits.model.base).paces
    assert 60 < race.pits.model.base < 90


@pytest.mark.parametrize("name", ["Monza", "Catalunya", "Budapest"])
def test_a_full_race_is_planned_with_few_stops(name):
    laps, base = {"Monza": (53, 82), "Catalunya": (66, 76), "Budapest": (70, 79)}[name]
    assert 1 <= len(best_plan(stint_model(name, base), laps, 21.0).stops) <= 3
