"""Gravel beds and wet ground (track/runoff.py, sim/runoff.py) against published measurements."""
import numpy as np
import pytest

from f1sim.car.dynamic import GRAVITY
from f1sim.car.params import CARS
from f1sim.race.race import STANDING_S, Race
from f1sim.sim.batch import BatchSim
from f1sim.sim.runoff import WET_PAINT, RunOff
from f1sim.sim.weather import Sky, Weather, wet_grip
from f1sim.track.kerbs import kerb_types, load_kerbs
from f1sim.track.road import KERB_GRIP
from f1sim.track.runoff import NAMES, SURFACES

CAR = "f1-2025-calibrated"
MU = (CARS[CAR].mu_front + CARS[CAR].mu_rear) / 2


def on(surface, speed, effects=(), cars=1, beyond=12.0):
    """Cars on an endless straight field of one surface beside the road at Silverstone."""
    ground = RunOff()
    sim = BatchSim(["Silverstone"], cars, CAR, effects=[*effects, ground])
    sim.free_drive = True
    ground._bands[:], ground._until[:], ground.barrier[:] = NAMES.index(surface), np.inf, 1e3
    ground._kind[:] = 0
    for c in range(cars):
        sim.place(c, 200.0, sim.tracks[0].widths_at(200.0)[1] + beyond, speed)
    return sim


def stop(sim, pedal, until=0.0, steps=1200):
    """(metres, seconds) in which the car slows down to `until` m/s."""
    metres = 0.0
    for k in range(steps):
        if sim.v[0] <= until + 0.3:
            return metres, k * sim.dt
        sim.step(np.array([[0.0, pedal]]))
        metres += sim.v[0] * sim.dt
    raise AssertionError("it never slowed down")


def test_a_rolling_car_stops_in_gravel_as_measured():
    """Eleven coasting tests from 46 km/h: 0.242 g on average, as v^2 over twice the distance (mdpi.com/2071-1050/12/5/1761)."""
    speed = 46.2 / 3.6
    losses = []
    for surface in ("gravel", "asphalt"):  # what an F1 car loses on asphalt too, its engine and its wings, is not the gravel's
        sim, metres = on(surface, speed), 0.0
        while sim.v[0] > 0.5 * speed:
            sim.step(np.zeros((1, 2)))
            metres += sim.v[0] * sim.dt
        losses.append(0.75 * speed**2 / (2 * GRAVITY * metres))
    assert losses[0] - losses[1] == pytest.approx(0.242 - 0.016, abs=0.02)


def test_a_formula_1_car_that_brakes_into_gravel_slows_down_as_schumacher_did():
    """Silverstone 1999: 1.1 g on average from below 204 km/h to 107 km/h, with the rear brakes gone (atlasf1.com/news/1999/1438.htm)."""
    sim = on("gravel", 190 / 3.6)
    _, seconds = stop(sim, -1.0, until=107 / 3.6)
    assert 0.9 < (190 - 107) / 3.6 / seconds / GRAVITY < 1.5


def test_a_car_that_has_stopped_in_gravel_stays_and_one_with_speed_drives_out():
    slow, fast = on("gravel", 1.0), on("gravel", 12.0)
    for sim in (slow, fast):
        for _ in range(160):
            sim.step(np.array([[0.0, 1.0]]))
    assert slow.runoff.stuck[0] and slow.travelled[0] < 5.0
    assert fast.v[0] > 9.0 and not fast.runoff.stuck[0]


def test_a_stopped_car_can_leave_grass_and_asphalt():
    for surface in ("grass", "asphalt"):
        sim = on(surface, 0.0)
        for _ in range(100):
            sim.step(np.array([[0.0, 0.5]]))
        assert sim.v[0] > 3.0 and not sim.runoff.stuck[0], surface


def test_gravel_never_pushes_a_car():
    sim = on("gravel", 6.0)
    for _ in range(300):
        before = sim.v[0]
        sim.step(np.zeros((1, 2)))
        assert 0 <= sim.v[0] <= before + 1e-9
    assert sim.v[0] < 0.1


def test_a_race_retires_a_car_that_is_stuck_and_the_marshals_see_it():
    from f1sim.race.control import RaceControl
    race = Race("Silverstone", 1, 3, CAR, effects=[RunOff()])
    race.sim.runoff._bands[:], race.sim.runoff._until[:] = NAMES.index("gravel"), np.inf
    control = RaceControl(race)
    race.place(0, 900.0, race.sim.tracks[0].widths_at(900.0)[1] + 4.0, 2.5)
    flags = 0
    for _ in range(int((STANDING_S + 12) / race.sim.dt)):
        race.step(np.array([[0.0, 1.0]]))
        control.update()
        flags = max(flags, control.flags.max())
    assert race.out[0] and flags > 0


# -------------------------------------------------------------------- water

def grip_on(surface, water, beyond=12.0, kerbs=False):
    sky = Sky(Weather(water=water, rain=0.0))
    sim = on(surface, 0.0, effects=[sky], beyond=beyond)
    if kerbs:
        sim.runoff._kind[:] = 1
    for _ in range(2):  # the weather's film is that of the step before
        felt = sim._conditions(np.zeros((1, 2)))
    return felt[0, 0]


def test_wet_grass_is_as_slippery_as_measured():
    dry, wet = grip_on("grass", 0.0) * MU, grip_on("grass", 5.0) * MU
    assert dry == pytest.approx(0.37, abs=0.01)
    assert 0.21 <= wet <= 0.24  # locked wheels on wet rye-grass


def test_wet_gravel_is_not():
    assert grip_on("gravel", 0.0) * MU == pytest.approx(0.56, abs=0.01)
    assert grip_on("gravel", 5.0) * MU == pytest.approx(SURFACES["gravel"].wet, abs=0.01)


def test_wet_asphalt_beside_the_road_loses_what_the_road_loses():
    share = SURFACES["asphalt"].share
    assert grip_on("asphalt", 1.0) == pytest.approx(share * grip_on("asphalt", 0.0) / share * wet_grip(1.0, 0.0, 0), rel=0.08)


def test_a_wet_kerb_is_more_slippery_than_the_wet_road():
    wide = CARS[CAR].track_width / 2 + 0.5  # all four wheels over the line, the left ones beyond the kerb
    dry, wet = (grip_on("asphalt", w, beyond=-CARS[CAR].track_width / 2 + 0.5, kerbs=True) for w in (0.0, 3.0))
    road = grip_on("asphalt", 3.0, beyond=-wide) / grip_on("asphalt", 0.0, beyond=-wide)
    assert dry == pytest.approx((1 + KERB_GRIP) / 2, abs=0.01)
    assert wet / dry == pytest.approx(road * (1 + KERB_GRIP * (1 - WET_PAINT)) / (1 + KERB_GRIP), rel=0.02)


def test_the_kerbs_of_the_corrected_car_come_from_the_file():
    sim = on("asphalt", 0.0)
    assert sim.runoff._kind.shape[1:] == (len(sim.tracks[0].s), 2)
    assert (load_kerbs(sim.tracks[0]).kind > 0).any() and kerb_types().names[0] == "none"
