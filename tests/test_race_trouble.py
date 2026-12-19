"""What drivers and pit walls do about wrecks, damage and breakdowns (race/drivers.py, race/pitstops.py)."""
import numpy as np
import pytest

from f1sim.race.drivers import RaceDrivers
from f1sim.race.race import Race
from f1sim.race.strategy import Decision
from f1sim.sim.damage import Damage, DamageParams
from f1sim.sim.pressure import Pressures
from f1sim.sim.wheels import Wheels

SAFE = DamageParams(engine=0.0, gearbox=0.0, brakes=0.0, hydraulics=0.0, puncture=0.0, worn_puncture=0.0)


def drive(race, seconds, until=lambda race: False):
    drivers = RaceDrivers(race, pace=np.full(race.sim.n_cars, 0.95))
    while race.t < seconds and not until(race):
        race.step(drivers.act())
    return drivers


@pytest.mark.parametrize("at, apart, aside", [(1500.0, 25.0, -1.0), (2600.0, 20.0, -4.0),
                                              (800.0, 12.0, 3.0), (800.0, 40.0, -3.0)])
def test_a_car_finds_its_way_between_staggered_wrecks(at, apart, aside):
    race = Race("Spielberg", cars=3, laps=2)
    race.place(0, distance=at - 250.0, speed=40.0)
    race.place(1, distance=at, lateral=aside)
    race.place(2, distance=at + apart, lateral=-aside)
    race.out[1:] = True
    drive(race, 50.0, until=lambda r: r.distance[0] > at + 120 or r.out[0])
    assert race.distance[0] > at + 120 and not race.out[0]


def test_a_driver_feels_damage_also_without_tyre_wear_and_weather():
    race = Race("Spielberg", cars=2, laps=2, effects=[Damage(SAFE)])
    race.damage.nose[0] = 1.0
    drivers = RaceDrivers(race)
    assert drivers._feel()[0] < 0.97 and drivers._feel()[1] == 1.0


def with_pits(laps=3):
    race = Race("Spielberg", cars=2, laps=laps, wearing=True, pits=True, fuel=20,
                effects=[Wheels(), Pressures(), Damage(SAFE)])
    race.pits._strategist = lambda now, model: Decision(None, 0.0, "stay out")
    return race


def test_a_car_that_has_broken_down_is_not_called_in():
    race = with_pits()
    race.place(0, distance=race.pits.lane.entry_s - 350.0, speed=40.0)
    race.damage.nose[0] = 1.0
    race.damage.stopped[0] = True
    race.pits.calls[0] = 1
    race.pits.before_step()
    assert race.pits.calls[0] == -1


def test_a_car_with_a_flat_tyre_is_called_in_while_a_lap_is_left(wheel=1):
    race = with_pits(laps=2)
    race.place(0, distance=race.pits.lane.entry_s - 350.0, speed=40.0)
    race.trouble._pressures.puncture(0, wheel)
    race.pits.before_step()
    assert race.pits.calls[0] >= 0


@pytest.mark.parametrize("from_m", [700.0, 1900.0, 2900.0])
@pytest.mark.parametrize("wheel", [0, 1, 2, 3])
def test_a_car_with_a_flat_tyre_gets_round_to_the_pits(wheel, from_m):
    race = with_pits()
    race.place(0, distance=from_m, speed=50.0)
    race.place(1, distance=from_m - 80.0, speed=45.0)
    race.trouble._pressures.puncture(0, wheel)
    drive(race, 200.0, until=lambda r: r.pits.stops[0] or r.out[0])
    assert race.pits.stops[0] == 1 and not race.out[0]


def test_driving_into_the_pit_lane_is_not_logged_as_leaving_the_road():
    from f1sim.viewer.grand_prix import RaceSession
    session = RaceSession("Spielberg", cars=1, laps=3)
    race = session.race
    race.place(0, distance=race.pits.lane.entry_s - 150.0, speed=30.0)
    race.pits.calls[0] = 1
    for _ in range(int(15 / race.sim.dt)):
        session.step()
    assert race.pits.inside[0] and not [e for e in session.telemetry.events if e["event"] == "off track"]
