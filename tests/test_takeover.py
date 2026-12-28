"""Taking the wheel of any car during a race, and giving it back to its driver."""
import numpy as np
import pytest

from f1sim.viewer.field import Entrant
from f1sim.viewer.grand_prix import RaceSession


def coast(obs):
    return np.tile(np.array([0.0, 0.2], dtype=np.float32), (len(obs), 1))


FIELD = (Entrant("CrossQ", coast, 0.6, ("Spielberg",)), Entrant("Rules"), Entrant("Other rules"))


def started(seconds=4.0, **options):
    session = RaceSession("Spielberg", laps=2, field=FIELD, **options)
    while session.race.t < 0:  # the lights are on
        session.step()
    for _ in range(int(seconds / session.sim.dt)):
        session.step()
    return session


def test_any_car_can_be_taken_over_while_it_drives_and_then_obeys_the_keys():
    session = started()
    assert session.player is None and session.sim.v[1] > 20
    session.help_level = "raw"
    assert session.take_over(1)
    assert session.player == 1 and session.race.pits.own_call[1]
    for _ in range(12):
        session.step({"brake"})
    assert session.sim.last_pedal[1] == pytest.approx(-1.0) and session.sim.last_pedal[2] > 0
    assert next(row.name for row in session.tower() if row.car == 1) == "You"


def test_its_driver_keeps_the_car_until_the_first_key_and_then_lets_go_step_by_step():
    session, other = started(3.5), started(3.5)  # still on the throttle 3 s later
    session.take_over(1)
    assert session.waits_for_player
    for _ in range(60):
        session.step()
        other.step()
    assert np.array_equal(session.sim.x, other.sim.x) and session.waits_for_player    # as if nobody had asked for the car
    before, pedals = session.sim.last_pedal[1], []
    assert before > 0.5
    for _ in range(12):
        session.step({"brake"})
        pedals.append(session.sim.last_pedal[1])
    assert not session.waits_for_player and before > pedals[0] > pedals[1] > pedals[2] and pedals[2] < -0.3   # brakes cannot wait


def test_the_throttle_goes_over_more_slowly_than_the_brakes():
    session = started()
    session.take_over(1)
    before, pedals = session.sim.last_pedal[1], []
    for _ in range(12):
        session.step({"left"})
        pedals.append(session.sim.last_pedal[1])
    assert before > pedals[0] > pedals[3] > pedals[-1] >= 0


def test_a_car_that_stands_is_yours_at_once():
    session = started(0.0)
    session.take_over(1)
    assert not session.waits_for_player


def test_the_steering_carries_on_from_where_the_driver_held_it():
    session = started()
    session.sim.last_steer[1] = 0.4
    session.take_over(1)
    session.keys.drive({"throttle"}, None, session.sim, 1, 1.0, "raw")
    assert 0.1 < session.keys.steer < 0.4


def test_handing_back_returns_the_car_to_its_driver_and_its_own_pit_calls():
    session = started()
    session.take_over(1)
    for _ in range(20):
        session.step(frozenset())
    session.hand_back()
    assert session.player is None and not session.race.pits.own_call.any()
    before = session.race.distance[1]
    for _ in range(100):
        session.step({"brake"})  # the keys no longer reach the car
    assert session.race.distance[1] > before + 150 and not session.race.out[1]
    assert next(row.name for row in session.tower() if row.car == 1) == "Rules"


def test_taking_a_second_car_gives_the_first_one_back():
    session = started()
    session.take_over(0)
    session.take_over(2)
    assert session.player == 2 and list(session.race.pits.own_call) == [False, False, True]


def test_a_car_that_is_out_or_has_finished_cannot_be_taken():
    session = started()
    session.race.out[1] = True
    session.race.finish_time[2] = 100.0
    assert not session.take_over(1) and not session.take_over(2) and session.player is None


def test_the_rules_drive_the_further_car_once_it_is_handed_back():
    session = started(0.0, player=True)
    assert session.player == 3
    session.hand_back()
    for _ in range(100):
        session.step()
    assert session.sim.v[3] > 20 and session.tower()[-1].name != "You"


def test_the_next_race_starts_with_the_same_car_in_your_hands():
    session = started(1.0)
    session.take_over(1)
    session.restart()
    assert session.player == 1 and session.race.pits.own_call[1] and len(session.labels) == 3
