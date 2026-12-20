"""The battery over a race: spent on the best places of the lap, and no more than each lap gives back."""
import numpy as np
import pytest

from f1sim.race.full_race import full_race
from f1sim.sim.power_unit import ERS_MODES, PowerUnit
from f1sim.viewer.grand_prix import RaceSession


def test_cars_of_a_race_on_the_corrected_car_manage_their_battery_and_trained_ones_do_not():
    modes = {}
    for car in ("f1-2025-corrected", "f1-2025"):
        race = full_race("Spielberg", 2, 2, *(() if car != "f1-2025" else (car,)))
        unit = next(e for e in race.sim.effects if isinstance(e, PowerUnit))
        modes[car] = unit.mode(0)[1]
    assert modes == {"f1-2025-corrected": "race", "f1-2025": "auto"}


def test_the_battery_lasts_and_the_motor_still_helps_after_many_laps():
    session = RaceSession("Spielberg", cars=1, laps=9)
    race, state, at_line, used = session.race, session.sim.condition.state, [], []
    capacity, lap, spent = session.sim.condition.car_params[0].store_capacity, 0, 0.0
    while not race.finished and race.t < 900:
        before = state.deployed[0]
        session.step()
        if race.laps_done[0] > lap:
            lap = race.laps_done[0]
            at_line.append(state.charge[0] / capacity)
            used.append(before / 1e6)
    assert len(at_line) == 9
    assert all(0.35 < share < 0.95 for share in at_line[2:])  # the first stop, on lap 2 or 3, leaves it nearly full
    assert at_line[-1] == pytest.approx(at_line[-3], abs=0.08)  # it has settled
    assert all(1.5 < mj <= 4.0 for mj in used[2:])


def test_a_player_can_choose_how_the_battery_is_used_and_the_driver_takes_it_back():
    session = RaceSession("Spielberg", cars=2, laps=2)
    unit = next(e for e in session.sim.effects if isinstance(e, PowerUnit))
    assert session.next_battery_mode() is None  # nobody drives
    session.take_over(1)
    assert [session.next_battery_mode() for _ in range(3)] == ["deploy", "harvest", "race"]
    session.next_battery_mode()
    assert unit.mode(1)[1] == "deploy" and unit.mode(0)[1] == "race"
    session.hand_back()
    assert unit.mode(1)[1] == "race"


def test_the_old_modes_keep_their_numbers():
    assert ERS_MODES[:5] == ("auto", "harvest", "balanced", "deploy", "off")
