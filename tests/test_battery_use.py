"""Drivers spend the battery instead of carrying it round full: more in a fight, all of it on the last laps."""
from types import SimpleNamespace

import numpy as np
import pytest

from f1sim.race.battery import FILLED, FREE_AIR, RESERVE, BatteryUse
from f1sim.race.drivers import RaceDrivers
from f1sim.race.full_race import full_race
from f1sim.sim.energy_plan import Budget
from f1sim.sim.power_unit import PowerUnit

STORE = 4e6


def field(metres: list[float], charge: list[float], laps_to_go: int = 20):
    """A race that stands still, with cars at these places, and the battery use of its drivers."""
    n = len(metres)
    unit = PowerUnit()
    unit.budget = Budget(np.full(n, 1.5e6), np.full(n, STORE), np.full(n, STORE))
    condition = SimpleNamespace(state=SimpleNamespace(charge=STORE * np.array(charge)), car_params=[SimpleNamespace(store_capacity=STORE)] * n)
    sim = SimpleNamespace(n_cars=n, effects=[unit], v=np.full(n, 50.0), wearing=True, condition=condition)
    race = SimpleNamespace(sim=sim, distance=np.array(metres, dtype=float), absent=np.zeros(n, dtype=bool), laps=30, laps_done=np.full(n, 30 - laps_to_go))
    return race, BatteryUse(race)


def spends(race, use, chasing=None) -> np.ndarray:
    """J each car may spend on a lap that it starts with the charge it has now."""
    charge, budget = race.sim.condition.state.charge, race.sim.effects[0].budget
    budget._charge, budget.level = charge.copy(), charge.copy()
    use.update(np.zeros(race.sim.n_cars, dtype=bool) if chasing is None else chasing)
    budget.update(np.zeros(race.sim.n_cars, dtype=int), np.zeros(race.sim.n_cars), charge)
    return budget.joules


def test_a_car_in_free_air_spends_what_it_gets_back_and_no_more_at_its_usual_charge():
    race, use = field([5000, 3000], [FREE_AIR, 1.0])
    usual, full = spends(race, use)
    assert usual == pytest.approx(1.5e6)
    assert full > 1.5 * usual


def test_the_car_ahead_defends_with_its_battery_and_the_one_behind_saves_it_for_the_straight():
    """Spent evenly over the lap, as it was up to 0.2.23, the battery was near its reserve whenever an attack began."""
    race, use = field([5000, 4975, 3000], [0.6, 0.6, 0.6])
    ahead, behind, alone = spends(race, use)
    assert ahead > 1.3 * alone and ahead > 1.3 * behind
    assert behind > 0.5 * alone                    # but it does not fill up either: a full battery wastes what the brakes give


def test_a_fight_empties_the_battery_to_the_reserve_and_then_fills_it_again():
    race, use = field([5000, 4975], [0.6, 0.6])
    charge = race.sim.condition.state.charge
    seen = []
    for share in (0.6, RESERVE + 0.05, RESERVE - 0.01, 0.4, FILLED - 0.01, FILLED + 0.01, 0.4):
        charge[:] = share * STORE
        seen.append(bool(spends(race, use)[0] < 1.5e6))   # less than a lap gives back: it fills
    assert seen == [False, False, True, True, True, False, False]


def test_a_car_a_lap_down_is_no_rival():
    race, use = field([5000, 5000 - 4300, 2000], [0.6] * 3)
    use.update(np.zeros(3, dtype=bool))
    assert not use.fighting.any()


def test_nothing_is_kept_for_after_the_last_lap():
    race, use = field([5000, 3000], [0.5, 0.5], laps_to_go=1)
    assert spends(race, use) == pytest.approx([1.5e6 + 0.5 * STORE] * 2)


def test_cars_of_a_race_come_down_from_a_full_battery_and_use_most_of_its_range():
    race = full_race("Spielberg", 6, 5, seed=1)
    drivers, state, shares, laps = RaceDrivers(race), race.sim.condition.state, [], []
    while not race.finished and race.t < 420:
        race.step(drivers.act())
        shares.append(state.charge / STORE)
        laps.append(race.laps_done.copy())
    shares, laps = np.array(shares), np.array(laps)
    later = shares[(laps >= 2) & (laps < 5)]
    assert np.mean(later) < 0.6
    assert np.mean(later > 0.9) < 0.02
    assert np.ptp(later) > 0.4


def test_the_older_cars_drive_as_before():
    race = full_race("Spielberg", 2, 2, "f1-2025")
    assert RaceDrivers(race)._battery is None
