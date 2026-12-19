"""The race session with one car per trained model, with a car for the player, and what its timing tower says."""
import numpy as np
import pytest

from f1sim.race.control import GREEN, ControlParams, RaceControl
from f1sim.race.race import Race
from f1sim.viewer.field import Entrant, trained_field
from f1sim.viewer.grand_prix import RaceSession


def coast(obs):
    return np.tile(np.array([0.0, 0.2], dtype=np.float32), (len(obs), 1))


FIELD = (Entrant("FastTD3", coast, 1.0, ("Spielberg",)), Entrant("CrossQ", coast, 0.6, ("Spielberg",)), Entrant("Rules"))


def test_there_is_one_car_for_each_entrant_and_it_bears_its_name():
    session = RaceSession("Spielberg", laps=2, field=FIELD)
    assert [row.name for row in session.tower()] == ["FastTD3", "CrossQ", "Rules"]
    assert session.sim.n_cars == 3 and session.player is None
    assert [p is not None for p in session.drivers.policies] == [True, True, False]


def test_on_a_circuit_where_a_model_never_trained_the_rules_drive_its_car_and_the_name_says_so():
    session = RaceSession("Monza", laps=1, field=FIELD)
    assert session.tower()[0].name == "FastTD3 (rules)"
    assert all(p is None for p in session.drivers.policies)


def test_a_race_of_models_is_not_spent_behind_the_safety_car():
    race = Race("Spielberg", 2, 2)
    control = RaceControl(race, ControlParams(neutralise=False))
    race.place(0, 500.0, 0.0, speed=40.0)
    race.place(1, 900.0, 0.0, speed=40.0)
    for _ in range(int(6 / race.sim.dt)):
        race.step(np.array([[0.0, -1.0], [0.0, 0.3]]))
        control.update()
    assert control.flags.any() and control.state == GREEN


def test_the_player_drives_the_last_car_with_the_keys():
    session = RaceSession("Spielberg", laps=2, field=FIELD, player=True)
    assert session.player == 3 and session.tower()[-1].name == "You"
    for _ in range(20):
        session.step(frozenset())
    assert abs(session.sim.v[3]) < 0.5
    for _ in range(40):
        session.step({"throttle"})
    assert session.sim.v[3] > 10
    session.step(axes=(1.0, -1.0))
    assert session.sim.last_pedal[3] == pytest.approx(-1.0)


def test_a_player_in_the_gravel_is_put_back_on_the_road():
    session = RaceSession("Spielberg", laps=2, field=FIELD, player=True)
    race, me = session.race, session.player
    race.place(me, 800.0, race.sim.left[me] + 13.0, speed=20.0)
    session.step(frozenset())
    assert not race.out[me] and abs(race.sim.lateral[me]) < 1.0 and race.sim.v[me] == 0
    assert race.distance[me] == pytest.approx(800.0, abs=10.0)


def test_the_player_stops_when_asking_for_it_and_only_then():
    session = RaceSession("Spielberg", laps=3, field=FIELD, player=True)
    race, me, pits = session.race, session.player, session.race.pits
    assert pits.own_call[me] and not pits.own_call[:me].any()
    assert not session.player_called
    session.pit_request()
    assert session.player_called and pits.calls[me] >= 0
    session.pit_request()
    assert not session.player_called
    session.pit_request()
    race.place(me, pits.lane.entry_s - 20.0, 0.0, speed=25.0)
    for _ in range(int(60 / race.sim.dt)):
        session.step({"throttle"} if not pits.inside[me] else frozenset())
        if pits.stops[me]:
            break
    assert pits.stops[me] == 1


def test_lapped_cars_show_laps_and_not_a_misleading_time():
    session = RaceSession("Spielberg", laps=3, field=FIELD)
    session.race.finish_time[:] = [200.0, 215.0, 203.0]
    session.race.flag_laps[:] = [3, 3, 2]
    assert [row.gap for row in session.tower()] == ["200.0 s", "+15.0 s", "+1 lap"]
    assert {row.status for row in session.tower()} == {"finished"}


def test_the_field_of_trained_models_is_one_car_for_each_algorithm_and_the_rules():
    field = trained_field()
    if len(field) < 8:
        pytest.skip("the trained models are not on this computer")
    assert len({entrant.name for entrant in field}) == len(field) == 8
    assert field[-1].policy is None and all(entrant.tracks == ("Spielberg",) for entrant in field[:-1])
    assert field[0].policy(np.zeros((1, 42), dtype=np.float32)).shape == (1, 2)
