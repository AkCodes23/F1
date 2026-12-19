"""Saving fuel and tyres (race/saving.py)."""
import numpy as np
import pytest

from f1sim.race.drivers import RaceDrivers
from f1sim.race.race import Race
from f1sim.race.saving import Saving

PACE = 1.0
LESS_WEAR = 0.97  # full saving was measured at about 5% less wear (docs/FEATURES.md); 3% leaves room for small changes


def run(laps, fuel, tyres, automatic=False, kg=30.0):
    """One car alone. Returns (race, saving) after `laps` flying laps."""
    race = Race("Spielberg", cars=1, laps=laps, wearing=True, fuel=kg)
    saving = Saving(race, automatic=automatic)
    saving.set(0, fuel=fuel, tyres=tyres)
    drivers = RaceDrivers(race, pace=np.array([PACE]), saving=saving)
    while not race.finished and race.t < 200 * laps:
        race.step(drivers.act())
    assert not race.out[0] and race.finished
    return race, saving


@pytest.fixture(scope="module")
def flat_out():
    return run(2, 0.0, 0.0)[0]


def test_lifting_early_saves_fuel_and_costs_little_time(flat_out):
    race, _ = run(2, 1.0, 0.0)
    burnt = [30.0 - r.sim.condition.state.fuel[0] for r in (flat_out, race)]
    assert burnt[1] < 0.97 * burnt[0]
    assert 0 < race.finish_time[0] - flat_out.finish_time[0] < 0.04 * flat_out.finish_time[0]


def test_driving_gently_saves_the_tyres_and_costs_time(flat_out):
    race, _ = run(2, 0.0, 1.0)
    wear = [r.sim.condition.state.wear_front[0] + r.sim.condition.state.wear_rear[0] for r in (flat_out, race)]
    assert wear[1] < LESS_WEAR * wear[0] and race.finish_time[0] > flat_out.finish_time[0]


def test_a_driver_at_full_pace_does_not_slide_on_cold_tyres():
    race = Race("Spielberg", cars=1, laps=1, wearing=True, fuel=30.0)  # no weather: the driver still has to notice
    drivers, most = RaceDrivers(race, pace=np.ones(1)), 0.0
    while not race.finished and race.t < 200:
        race.step(drivers.act())
        most = max(most, abs(np.degrees(np.arctan2(race.sim.vy[0], max(race.sim.v[0], 1.0)))))
    assert race.finished and most < 15  # it was 86 degrees when the driver took the tyres for warm


def test_saving_nothing_changes_nothing(flat_out):
    race = Race("Spielberg", cars=1, laps=2, wearing=True, fuel=30.0)
    drivers = RaceDrivers(race, pace=np.array([PACE]))
    while not race.finished:
        race.step(drivers.act())
    assert race.finish_time[0] == flat_out.finish_time[0]


def test_a_car_that_is_short_of_fuel_starts_to_save_and_one_with_plenty_does_not():
    race = Race("Spielberg", cars=2, laps=10, wearing=True)
    saving = Saving(race)
    race.sim.condition.state.fuel[:] = 10.0, 60.0
    saving.review(np.array([1.5, 1.5]), np.zeros(2), np.array([9, 9]))  # kg and wear of the last lap, laps to go
    assert saving.fuel[0] > 0 and saving.fuel[1] == 0


def test_levels_outside_the_range_and_a_race_without_wear_are_refused():
    with pytest.raises(ValueError, match="wearing"):
        Saving(Race("Spielberg", cars=1, laps=1))
    with pytest.raises(ValueError, match="fuel"):
        Saving(Race("Spielberg", cars=1, laps=1, wearing=True)).set(0, fuel=1.2)
