"""The six slicks of 2025 and what Pirelli brought to each circuit."""
from dataclasses import replace

import numpy as np
from pathlib import Path
import pytest

from f1sim.car.compounds import C1, C6, CIRCUITS, SLICKS, compounds_at, for_circuit
from f1sim.car.condition_kernel import tyre_grip
from f1sim.car.condition_params import HARD, MEDIUM, SOFT, ConditionParams
from f1sim.track import catalog_v2


def test_every_circuit_has_its_tyres():
    assert set(CIRCUITS) == set(catalog_v2.CIRCUITS) | set(catalog_v2.WAITING)


def test_nominations_go_from_soft_to_hard():
    for name, circuit in CIRCUITS.items():
        soft, medium, hard = circuit.slicks
        assert C6 >= soft > medium > hard >= C1, name


@pytest.mark.parametrize("name, names", [("Monza", ("C5", "C4", "C3")), ("Spa", ("C4", "C3", "C1")),
                                         ("Austin", ("C4", "C3", "C1")), ("Monaco", ("C6", "C5", "C4")),
                                         ("Sakhir", ("C3", "C2", "C1")), ("Silverstone", ("C4", "C3", "C2")),
                                         ("MexicoCity", ("C5", "C4", "C2")), ("Imola", ("C6", "C5", "C4")),
                                         ("Lusail", ("C3", "C2", "C1"))])
def test_names_are_those_of_the_fia_notes(name, names):
    assert compounds_at(name) == names


@pytest.mark.parametrize("field", ["grip", "wear", "grain", "ageing"])
def test_softer_rubber_grips_more_and_suffers_more(field):
    assert np.all(np.diff([getattr(slick, field) for slick in SLICKS]) > 0)


def test_the_medium_is_the_measure_of_grip_so_that_wet_tyres_keep_their_crossovers():
    base = ConditionParams()
    for name in CIRCUITS:
        p = for_circuit(name)
        assert p.compound_grip[MEDIUM] == 1.0
        assert p.compound_grip[SOFT] > 1.0 > p.compound_grip[HARD]
        for field in ("ideal_temp", "grain_rate", "ageing_rate"):
            assert getattr(p, field)[3:] == getattr(base, field)[3:]


def test_wet_tyres_wear_as_they_did():
    base = ConditionParams()
    per_joule = lambda p: np.divide.outer(p.wear_rate[3:], p.wear_energy)
    for name in CIRCUITS:
        np.testing.assert_allclose(per_joule(for_circuit(name)), per_joule(base))


def test_the_car_keeps_its_own_engine():
    base = replace(ConditionParams(), engine_power=630e3, dry_mass=801.0)
    p = for_circuit("Monza", base)
    assert (p.engine_power, p.dry_mass) == (630e3, 801.0)


def test_an_abrasive_road_wears_the_same_rubber_faster():
    hard_at_monza, soft_at_sakhir = for_circuit("Monza").wear_rate[HARD], for_circuit("Sakhir").wear_rate[SOFT]
    assert compounds_at("Monza")[HARD] == compounds_at("Sakhir")[SOFT] == "C3"
    assert soft_at_sakhir > hard_at_monza


def test_an_unknown_circuit_is_named():
    with pytest.raises(KeyError, match="Nowhere"):
        for_circuit("Nowhere")


def test_pressures_rise_on_the_road():
    for name, circuit in CIRCUITS.items():
        for start, running in zip(circuit.start_psi, circuit.running_psi):
            assert 18 < start < running <= 30, name


def test_a_hard_road_speeds_up_heat_damage_as_much_as_wear():
    """The same C3 in Monza and Sakhir: one factor of the road for all that a tyre loses for good."""
    monza, sakhir = for_circuit("Monza"), for_circuit("Sakhir")
    wear = sakhir.wear_rate[SOFT] / monza.wear_rate[HARD]
    assert wear > 2  # real races: 0.133 against 0.024 s a lap
    assert sakhir.ageing_rate[SOFT] / monza.ageing_rate[HARD] == pytest.approx(wear)


def test_the_road_is_the_abrasion_class_times_what_races_showed():
    for name, circuit in CIRCUITS.items():
        assert circuit.road == pytest.approx(circuit.abrasion * circuit.measured)
        assert 0.15 < circuit.measured < 3, name
    unmeasured = {name for name, circuit in CIRCUITS.items() if circuit.measured == 1}
    assert unmeasured == {"Melbourne", "Silverstone", "Spa", "LasVegas"}  # wet in 2025, and a circuit that is not driven


def test_every_race_that_was_measured_says_what_it_needs():
    from f1sim.realism.tyres import FUEL, RACES, WAYS, brought
    measured = {name for name, circuit in CIRCUITS.items() if circuit.measured != 1}
    assert set(RACES) == set(WAYS) == set(FUEL) == measured
    for name, race in RACES.items():
        assert set(race.loss) == set(WAYS[name]) == set(FUEL[name]) <= set(brought(name)), name
        assert all(low <= real <= high for real, low, high, _ in race.loss.values())
        assert all(0 < kg < 110 for kg in FUEL[name].values())


def test_a_race_of_another_year_brings_its_own_tyres_and_road():
    now, then = for_circuit("Austin"), for_circuit("Austin", slicks=(4, 3, 2), road=1.0)
    c2, c1 = SLICKS[1], SLICKS[0]
    assert then.wear_rate[2] == pytest.approx(c2.wear) and then.ageing_rate[2] == pytest.approx(c2.ageing)
    assert now.wear_rate[2] == pytest.approx(c1.wear * CIRCUITS["Austin"].road)


def test_the_fit_of_the_roads_forgives_what_lies_inside_the_measured_range():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fit_tyre_roads", Path(__file__).resolve().parents[1] / "tools/fit_tyre_roads.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    table = {"C3": 0.045 * tool.FACTORS}  # in Baku the C3 lost 0.043 s, range 0.039 to 0.049
    inside, outside = (float(tool.miss("Baku", table, np.log(factor))) for factor in (0.95, 2.0))
    assert inside < 1e-3 and outside == pytest.approx(0.09 - 0.049 + tool.TIE * 0.047, rel=0.1)
def test_a_new_tyre_has_the_whole_step_and_a_used_one_half_of_it():
    for name, circuit in CIRCUITS.items():
        p = for_circuit(name)
        steps = np.array([SLICKS[n - 1].grip for n in circuit.slicks]) / SLICKS[circuit.slicks[MEDIUM] - 1].grip - 1.0
        new, used = (_grip(p, wear) for wear in (0.0, 10 * p.fresh_wear))
        np.testing.assert_allclose(new[:3] / new[MEDIUM] - 1.0, steps, atol=1e-9)
        np.testing.assert_allclose(used[:3] / used[MEDIUM] - 1.0, 0.5 * steps, atol=1e-5)


def test_what_a_tyre_has_only_when_new_can_help_or_cost_but_never_all_its_grip():
    replace(ConditionParams(), fresh_grip=(0.01, 0.0, -0.01, 0.0, 0.0))
    with pytest.raises(ValueError, match="fresh_grip"):
        replace(ConditionParams(), fresh_grip=(0.01, 0.0, -1.0, 0.0, 0.0))


def _grip(p, wear: float) -> np.ndarray:
    """Of each compound at its best temperature."""
    table = p.record()[0]
    return np.array([tyre_grip(p.ideal_temp[kind], p.ideal_temp[kind], wear, 0.0, kind, 0, table) for kind in range(5)])
