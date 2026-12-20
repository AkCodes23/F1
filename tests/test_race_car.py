"""The corrected car as it goes into a race: wings for the circuit, measured gears, the newer effects (car/race_car.py)."""
import pytest

from f1sim.car.params import CARS
from f1sim.car.race_car import CORRECTED, MEASURED_GEARS, race_car
from f1sim.car.wings import DRAG_AREA
from f1sim.sim.airflow import Airflow
from f1sim.sim.drivetrain import Drivetrain
from f1sim.sim.full import all_effects
from f1sim.sim.ride import Ride


def test_cars_that_drivers_were_trained_on_are_left_alone():
    assert race_car("f1-2025", "Monza") is CARS["f1-2025"]


def test_the_corrected_car_gets_wings_and_gears():
    monza, budapest = race_car(CORRECTED, "Monza"), race_car(CORRECTED, "Budapest")
    assert monza.drag_area == pytest.approx(DRAG_AREA["Monza"], abs=0.01) and monza.lift_area < budapest.lift_area
    assert monza.gear_m_per_rev == MEASURED_GEARS


def test_gears_rise():
    assert list(MEASURED_GEARS) == sorted(MEASURED_GEARS) and len(MEASURED_GEARS) == 8


def test_the_newer_effects_join_only_when_asked_and_before_ride():
    kinds = lambda effects: [type(e) for e in effects]
    assert not {Airflow, Drivetrain} & set(kinds(all_effects()))
    more = kinds(all_effects(corrected=True))
    assert {Airflow, Drivetrain} < set(more) and more[-1] is Ride


def test_a_race_puts_the_corrected_car_in_its_wings_and_the_circuits_air():
    from f1sim.sim.weather import Sky
    from f1sim.track.facts import FACTS
    from f1sim.viewer.grand_prix import RaceSession
    session = RaceSession("Spielberg", cars=2, laps=1)
    sim = session.sim
    sky = next(e for e in sim.effects if isinstance(e, Sky))
    assert sky.weather.altitude == FACTS["Spielberg"].altitude_m
    assert sim.car == race_car(CORRECTED, "Spielberg", sky.weather.density)
    assert any(isinstance(e, Airflow) for e in sim.effects)


def test_a_race_of_trained_models_keeps_the_car_and_air_they_learned_in():
    from f1sim.viewer.grand_prix import RaceSession
    sim = RaceSession("Spielberg", cars=2, laps=1, car="f1-2025").sim
    assert sim.car is CARS["f1-2025"] and not any(isinstance(e, Airflow) for e in sim.effects)


def test_a_season_races_the_same_car_as_the_window():
    from f1sim.sim.weather import Sky
    from f1sim.race.sessions import RealSimulator
    from f1sim.viewer.field import Entrant
    from f1sim.viewer.grand_prix import RaceSession
    window = RaceSession("Monza", cars=2, laps=1).sim
    season = RealSimulator([Entrant("A"), Entrant("B")])._open("Monza", (1, 0), 1, 0)[0].sim
    assert season.car == window.car == race_car(CORRECTED, "Monza", next(e for e in window.effects if isinstance(e, Sky)).weather.density)
    assert [type(e) for e in season.effects] == [type(e) for e in window.effects]


def test_another_circuit_brings_its_own_wings():
    from f1sim.viewer.grand_prix import RaceSession
    session = RaceSession("Monza", cars=2, laps=1)
    session.change_track("Spielberg")
    fresh = RaceSession("Spielberg", cars=2, laps=1)
    assert session.sim.names == ["Spielberg"] and session.sim.car == fresh.sim.car
