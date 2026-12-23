"""The battery over a race: spent on the best places of the lap, and no more than each lap gives back."""
import numpy as np
import pytest

from f1sim.race.full_race import full_race
from f1sim.sim.power_unit import ERS_MODES, PowerUnit
from f1sim.viewer.grand_prix import BATTERY_MODES, RaceSession


def test_cars_of_a_race_on_the_corrected_car_manage_their_battery_and_trained_ones_do_not():
    modes = {}
    for car in ("f1-2025-corrected", "f1-2025"):
        race = full_race("Spielberg", 2, 2, *(() if car != "f1-2025" else (car,)))
        unit = next(e for e in race.sim.effects if isinstance(e, PowerUnit))
        modes[car] = unit.mode(0)[1]
    assert modes == {"f1-2025-corrected": "race", "f1-2025": "auto"}


def test_the_battery_lasts_and_the_motor_still_helps_after_many_laps():
    session = RaceSession("Spielberg", cars=1, laps=9)
    race, state, at_line, used, motor = session.race, session.sim.condition.state, [], [], [0.0]
    capacity, lap, peak = session.sim.condition.car_params[0].store_capacity, 0, 0.0
    while not race.finished and race.t < 900:
        peak = max(peak, float(state.deployed[0]))
        session.step()
        motor[-1] += max(session.sim.condition.outputs.ers_drive_power[0], 0) * session.sim.dt / 1e6
        if race.laps_done[0] > lap:
            lap = race.laps_done[0]
            at_line.append(state.charge[0] / capacity)
            used.append(peak / 1e6)
            peak = 0.0
            motor.append(0.0)
    assert len(at_line) == 9
    assert all(0.35 < share < 0.95 for share in at_line[2:6])  # the first stop, on lap 2 or 3, leaves it nearly full
    assert at_line[-1] < 0.2 < at_line[-3]  # emptied over the last laps
    assert all(0.8 < mj <= 4.0 for mj in used[2:])  # out of the store; the MGU-H feeds the motor besides
    assert all(2.5 < mj < 5.0 for mj in motor[2:9])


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


@pytest.mark.parametrize("mode", BATTERY_MODES)
def test_an_attack_leaves_the_battery_mode_of_the_player_alone(mode):
    session = RaceSession("Spielberg", cars=2, laps=2)
    unit = next(e for e in session.sim.effects if isinstance(e, PowerUnit))
    boost, attacks = session.drivers.boost, np.array([False, True])
    session.take_over(1)
    while session.next_battery_mode() != mode:
        pass
    for attacking in (attacks, ~attacks, attacks):
        boost.use(attacking)
        assert unit.mode(1)[1] == mode
    session.hand_back()
    boost.use(attacks)
    assert unit.mode(1)[1] == "deploy"  # its driver attacks with it again


def test_a_car_taken_over_in_an_attack_does_not_stay_at_full_power():
    session = RaceSession("Spielberg", cars=2, laps=2)
    unit = next(e for e in session.sim.effects if isinstance(e, PowerUnit))
    boost = session.drivers.boost
    boost.use(np.array([False, True]))
    assert unit.mode(1)[1] == "deploy"
    session.take_over(1)
    session.step({"throttle"})
    assert unit.mode(1)[1] == "race"
    session.hand_back()
    assert unit.mode(1)[1] == "race"


def test_the_old_modes_keep_their_numbers():
    assert ERS_MODES[:5] == ("auto", "harvest", "balanced", "deploy", "off")


def test_budget_smooths_alternating_income_swings_and_resets_on_renew():
    import numpy as np
    from f1sim.sim.energy_plan import Budget

    budget = Budget(np.array([2.0e6]), np.array([4.0e6]), np.array([4.0e6]))
    # Lap 1: income appears low (1.5 MJ) at charge 2.4 MJ (on target)
    budget.update(np.array([0]), np.array([2.0e6]), np.array([3.5e6]))
    budget.update(np.array([1]), np.array([0.0]), np.array([3.5e6]))
    after_low = float(budget.joules[0])
    # Lap 2: income swings high (2.5 MJ) at charge 2.4 MJ (on target)
    budget.update(np.array([1]), np.array([2.0e6]), np.array([4.0e6]))
    budget.update(np.array([2]), np.array([0.0]), np.array([4.0e6]))
    after_high = float(budget.joules[0])
    assert 1.5e6 < after_low < 2.5e6
    assert abs(after_high - after_low) < 1.0e6
    budget.renew(0, 4.0e6)
    assert budget.joules[0] == pytest.approx(2.0e6)


def test_budget_ignores_non_sequential_lap_jumps_from_place():
    import numpy as np
    from f1sim.sim.energy_plan import Budget

    budget = Budget(np.array([2.0e6]), np.array([4.0e6]), np.array([4.0e6]))
    budget.update(np.array([3]), np.array([2.0e6]), np.array([4.0e6]))
    assert budget.joules[0] == pytest.approx(2.0e6)
    budget.update(np.array([4]), np.array([0.0]), np.array([4.0e6]))
    assert budget.joules[0] == pytest.approx(2.0e6 + 0.4 * (4.0e6 - 2.4e6))
