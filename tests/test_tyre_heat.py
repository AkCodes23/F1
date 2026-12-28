"""The tread of the 2025 tyres reacts within a second, the inside over laps, as measured on a real car (docs/CALIBRATION.md, "Heat of the tyres")."""
import numpy as np
import pytest

from f1sim.car.compounds import CIRCUITS, for_circuit
from f1sim.car.condition import Condition
from f1sim.car.condition_params import MEDIUM, ConditionParams
from f1sim.car.race_car import CORRECTED, race_car
from f1sim.sim.tyre_laps import DT, race_lap, stint


@pytest.fixture(scope="module")
def warm_lap():
    """Surface and inside of both axles over a warm lap of Catalunya, C."""
    lap, cond = race_lap("Catalunya", race_car(CORRECTED, "Catalunya")), Condition(1, for_circuit("Catalunya"))
    cond.reset(0)
    for _ in range(5):
        rows = []
        for v, front, rear in zip(lap.speed, lap.friction_front, lap.friction_rear):
            cond.step(DT, v, front, rear, 0, 0, 0, 0)
            s = cond.state
            rows.append((s.surface_front[0], s.surface_rear[0], s.core_front[0], s.core_rear[0]))
    return np.array(rows)


def test_the_tread_swings_and_the_inside_does_not(warm_lap):
    tread, inside = np.ptp(warm_lap[:, :2], axis=0), np.ptp(warm_lap[:, 2:], axis=0)
    assert (tread > 25).all() and (tread < 95).all()  # mean of an axle; real single tyres swing by 56 to 91 C
    assert (inside < 12).all()
    second = round(1 / DT)
    assert np.abs(warm_lap[second:, 2:] - warm_lap[:-second, 2:]).max() < 2.0


def test_the_inside_is_warmer_than_the_average_tread(warm_lap):
    mean = warm_lap.mean(axis=0)
    assert (mean[2:] > mean[:2]).all()


def test_a_rolling_tyre_warms_itself_and_older_cars_do_not():
    new, old = Condition(1, for_circuit("Monza")), Condition(1, ConditionParams())
    for cond in (new, old):
        cond.reset(0, tyre_temp=40)
        for _ in range(round(20 / DT)):
            cond.step(DT, 80.0, 0, 0, 0, 0, 0, 0)
    assert new.state.core_rear[0] > 45 and old.state.core_rear[0] < 40


def test_every_circuit_has_these_tyres():
    assert {for_circuit(name).surface_heat_capacity for name in CIRCUITS} == {(2400.0, 2400.0)}


def test_each_axle_runs_at_its_own_best_temperature_on_average():
    """One ideal for both put the front 7 C too low and the rear 7 C too high, and cost up to 1.2 s a lap in races."""
    away = []
    for name in ("Zandvoort", "Monza", "Budapest", "Spielberg", "Montreal", "Sakhir"):
        params = for_circuit(name)
        run = stint(race_lap(name, race_car(CORRECTED, name)), params, 13)
        away.append((run.surface[12, MEDIUM] + run.core[12, MEDIUM]) / 2 - params.ideal_temp[MEDIUM] - params.ideal_shift)
    assert np.abs(np.mean(away, axis=0)).max() < 6
