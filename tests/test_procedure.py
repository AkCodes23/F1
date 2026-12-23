"""Formation lap, the queue behind the safety car, and the rolling restart."""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.race.control import GREEN, RESTART, RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.models import ModelDrivers
from f1sim.race.procedure import GrandPrixControl
from f1sim.race.realism import GRAND_PRIX, SEASON
from f1sim.race.red_flag import FORMATION, race_control

TRACK, CARS = "Spielberg", 8


def grand_prix(laps=2, **changes):
    race = full_race(TRACK, CARS, laps, seed=0, realism=replace(GRAND_PRIX, **changes))
    control = race_control(race)
    return race, control, ModelDrivers(race, control, [None] * CARS, pace=np.full(CARS, 0.97), fast=True)


@pytest.fixture(scope="module")
def formation():
    race, control, drivers = grand_prix()
    state = race.sim.condition.state
    before = dict(place=race.distance.copy(), fuel=state.fuel.copy(), front=state.surface_front.copy(), disc=state.disc_front.copy())
    passed = False
    while control.state == FORMATION and race.t < 0:
        race.step(drivers.act())
        control.update()
        if control.state == FORMATION and race.sim.v.min() > 10:
            passed |= bool((np.diff(race.distance[np.argsort(-before["place"])]) > 0).any())
    after = dict(front=state.surface_front.copy(), disc=state.disc_front.copy(), place=race.distance.copy(), fuel=state.fuel.copy())
    while race.t < 12:
        race.step(drivers.act())
        control.update()
    return race, control, before, after, passed


def test_the_cars_drive_a_lap_in_order_and_stop_on_their_places(formation):
    race, _, before, after, passed = formation
    assert np.allclose(after["place"], before["place"] + race.sim.tracks[0].length) and not passed


def test_tyres_and_brakes_are_what_the_lap_and_the_wait_left(formation):
    _, _, before, after, _ = formation
    assert (np.abs(after["front"] - before["front"]) > 1).all() and (np.abs(after["disc"] - before["disc"]) > 10).all()
    assert np.ptp(after["disc"]) > 1  # every car its own; how far they lie apart depends on the brakes
    assert (after["front"] > 45).all() and np.allclose(after["fuel"], before["fuel"])


def test_the_lights_go_out_at_zero_and_everyone_races(formation):
    race, control, *_ = formation
    assert control.state == GREEN and not race.out.any() and (race.distance > 200).all() and (race.laps_done == 0).all()


def test_without_the_features_race_control_is_the_usual_one():
    race = full_race(TRACK, 2, 1, realism=replace(SEASON, red_flags=False))
    assert type(race_control(race)) is RaceControl


@pytest.fixture(scope="module")
def restart():
    """A safety car after 20 s. What happens behind it, and at the restart."""
    race, control, drivers = grand_prix(laps=30, formation_lap=False)
    seen, sent = [], False
    while race.t < 700 and not (sent and control.state == GREEN):
        race.step(drivers.act())
        control.update()
        if race.t > 20 and not sent:
            control._send_safety_car(race.distance)
            control._clear_for, sent = 0.0, True
        order = np.argsort(-race.distance)
        seen.append((race.t, control.state, race.distance[order], race.sim.v[order], int(order[0]), control._goes_at))
    crossed = race.distance.copy()
    for _ in range(100):
        race.step(drivers.act())
        control.update()
    return race, control, seen, crossed


def test_the_field_closes_up_before_the_restart(restart):
    """At some moment before the leader goes: how far the last car still was when the safety car left depends on where it was sent."""
    spread = min(row[2][0] - row[2][-1] for row in restart[2] if row[1] == RESTART)
    assert spread < 120 * CARS / 2, "metres from the first to the last car"


def test_the_leader_holds_the_field_until_it_goes_and_nobody_passes(restart):
    _, control, seen, _ = restart
    assert isinstance(control, GrandPrixControl) and control.state == GREEN
    rows = [row for row in seen if row[1] == RESTART]
    held = [row for row in rows if row[2][0] < row[5]]
    assert held and np.mean([row[3][0] for row in held]) < np.mean([row[3][0] for row in rows if row[2][0] >= row[5]])
    assert len({row[4] for row in rows}) == 1


def test_drs_stays_shut_for_another_lap(restart):
    race, control, _, _ = restart
    assert (control._drs_from > race.distance).any() and not race.eligible[race.distance < control._drs_from].any()
