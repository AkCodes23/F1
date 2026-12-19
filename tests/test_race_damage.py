"""Damage in a race: hits break cars, the pits mend them, drivers look after a broken car and go round a wreck."""
import numpy as np
import pytest

from f1sim.race.drivers import RaceDrivers
from f1sim.race.race import Race
from f1sim.sim.cooling import Cooling
from f1sim.sim.damage import Damage, DamageParams
from f1sim.sim.pressure import Pressures
from f1sim.sim.wheels import Wheels

NEVER = DamageParams(engine=0, gearbox=0, brakes=0, hydraulics=0, puncture=0, worn_puncture=0)


def race_with_damage(cars=1, laps=3, track="Monza", **options):
    return Race(track, cars=cars, laps=laps, wearing=True, fuel=20,
                effects=[Cooling(), Pressures(), Wheels(), Damage(NEVER)], **options)


def drive(race, drivers, seconds, until=lambda: False):
    for _ in range(int(seconds / race.sim.dt)):
        if until():
            return True
        race.step(drivers.act())
    return until()


def wreck(race, c, distance, lateral):
    race.place(c, distance, lateral)
    race.out[c] = True


def test_the_car_that_runs_into_another_breaks_its_nose_and_the_other_its_floor():
    race = race_with_damage(cars=2)
    race.place(0, 500.0, 0.0, speed=40.0)
    race.place(1, 493.0, 0.0, speed=50.0)
    for _ in range(20):
        race.step(np.zeros((2, 2)))
    assert race.damage.nose[1] > 0 and race.damage.floor[0] > 0
    assert race.damage.floor[1] == 0 and race.damage.nose[0] == 0


def test_a_broken_nose_is_replaced_in_a_longer_stop():
    race = race_with_damage(pits=True, track="Spielberg")
    drivers = RaceDrivers(race)
    drive(race, drivers, 20)
    race.damage.nose[0] = 0.5
    assert drive(race, drivers, 130, until=lambda: race.pits.stops[0] == 1)
    assert race.damage.nose[0] == 0
    assert race.pits._stand[0] == pytest.approx(2.5 + NEVER.nose_change_s, abs=0.1)


@pytest.mark.parametrize("wheel", range(4))
def test_a_car_with_a_flat_tyre_gets_to_the_pits(wheel):
    race = race_with_damage(pits=True, track="Spielberg")
    drivers = RaceDrivers(race)
    drive(race, drivers, 25)
    race.damage._pressures.puncture(0, wheel, 6.0)
    assert drive(race, drivers, 150, until=lambda: race.pits.stops[0] == 1 or race.out[0])
    assert race.running[0] and race.pits.stops[0] == 1


def test_a_car_that_breaks_down_stops_beside_the_racing_line_and_is_out_once_it_stands():
    race = race_with_damage()
    drivers = RaceDrivers(race)
    drive(race, drivers, 12)
    race.damage.stopped[0] = True
    race.step(drivers.act())
    assert race.running[0]
    assert drive(race, drivers, 60, until=lambda: race.out[0])
    off_line = race.sim.lateral[0] - drivers.paths.lateral(0, race.sim.s[0])
    beyond = max(race.sim.lateral[0] - race.sim.left[0], -race.sim.lateral[0] - race.sim.right[0])
    assert abs(off_line) > 1.0 and beyond < 2.0


@pytest.mark.parametrize("lateral", [-2.0, 0.0, 2.0])
def test_cars_go_round_a_wreck_instead_of_queueing_behind_it(lateral):
    race = race_with_damage(cars=5)
    for c in range(1, 5):
        race.place(c, 300.0 - 25.0 * c, 0.0, speed=50.0)
    wreck(race, 0, 600.0, lateral)
    race.cleared[:] = False
    drivers = RaceDrivers(race)
    race._out_for[0] = -1e9  # the marshals never come
    drive(race, drivers, 25)
    assert race.running[1:].all() and (race.distance[1:] > 700.0).all()


def test_a_car_waiting_right_behind_a_wreck_is_not_out_and_gets_round_it():
    race = race_with_damage(cars=2)
    race.place(1, 500.0, 0.0, speed=5.0)
    race.step(np.zeros((2, 2)))
    wreck(race, 0, 520.0, 0.0)
    race._out_for[0] = -1e9
    race.sim.v[1] = 0.0
    drive(race, RaceDrivers(race), 30)
    assert race.running[1] and race.distance[1] > 540.0


def test_waiting_in_a_queue_is_no_reason_to_be_out_but_standing_alone_is():
    race = race_with_damage(cars=3)
    for c, distance in enumerate((600.0, 590.0, 400.0)):
        race.place(c, distance, 0.0, speed=5.0)
    race.step(np.zeros((3, 2)))
    for _ in range(int(9 / race.sim.dt)):
        race.step(np.tile([0.0, -1.0], (3, 1)))
    assert race.out.tolist() == [True, False, True]


def test_damage_that_never_happens_changes_nothing():
    def run(effects):
        race = Race("Monza", cars=6, laps=2, wearing=True, seed=3, pits=True, effects=effects)
        drivers = RaceDrivers(race)
        drive(race, drivers, 40)
        return race.sim.x.copy(), race.sim.v.copy()
    quiet = DamageParams(engine=0, gearbox=0, brakes=0, hydraulics=0, puncture=0, worn_puncture=0, hit_from=90, hit_full=99,
                         hit_puncture=0)
    without = run([Pressures(), Wheels()])
    with_it = run([Pressures(), Wheels(), Damage(quiet)])
    assert np.array_equal(without[0], with_it[0]) and np.array_equal(without[1], with_it[1])
