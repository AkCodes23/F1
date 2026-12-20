"""Hills, banking, kerbs, grass, DRS zones and track limits act on the dynamic car as physics says."""
import numpy as np
import pytest

from f1sim.car.dynamic import GRAVITY
from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim
from f1sim.sim.drivers import CentrelineDriver
from f1sim.sim.dynamics import COND, FORCE
from f1sim.track.road import GRASS_GRIP, KERB_GRIP, circuits, load_road, reference_lap

CAR = CARS["f1-2025"]


def placed(track, s, speed=0.0, lateral=0.0, plain=False):
    sim = BatchSim([track], 1, CAR, plain=plain)
    sim.free_drive = True
    sim.place(0, s=s, speed=speed, lateral=lateral)
    return sim


def coast(sim, steps=3):
    before = sim.v[0]
    for _ in range(steps):
        sim.step(np.zeros((1, 2)))
    return (sim.v[0] - before) / (steps * sim.dt)


def test_simple_car_keeps_its_old_flat_circuits_and_dynamic_car_gets_the_current_ones():
    old, new = load_road("YasMarina", CARS["f1"]), load_road("YasMarina", CAR)
    assert old.track.length > 5500 > 5300 > new.track.length
    assert not old.slope.any() and new.slope.any()
    assert list(circuits(CAR)) and set(circuits(CARS["f1"])) == set(circuits(CAR)) and len(circuits(CAR)) == 23


def test_simple_car_drives_the_newer_circuits_without_their_hills():
    road = load_road("Monaco", CARS["f1"])
    assert road.track.length == load_road("Monaco", CAR).track.length and not road.height.any() and not road.drs.any()
    assert 60 < reference_lap("Monaco", CARS["f1"]) < 80


def test_gravity_pulls_back_uphill_and_forward_downhill():
    road = load_road("Spa", CAR)
    for k in (road.slope.argmax(), road.slope.argmin()):
        s = road.track.s[k]
        extra = coast(placed("Spa", s, 40)) - coast(placed("Spa", s, 40, plain=True))
        assert extra == pytest.approx(-GRAVITY * np.sin(road.slope[k]), abs=0.35)


def test_a_car_driving_the_wrong_way_feels_the_slope_reversed():
    road = load_road("Spa", CAR)
    s = road.track.s[road.slope.argmax()]
    gain = []
    for turned in (0.0, np.pi):
        sim = BatchSim(["Spa"], 1, CAR)
        sim.place(0, s=s, speed=30, heading_error=turned)
        gain.append(coast(sim, 1))
    assert gain[0] < gain[1] - 1.0


def test_a_dip_presses_the_car_down_and_a_crest_lifts_it():
    road = load_road("Spa", CAR)
    for k, sign in ((road.crest.argmax(), 1), (road.crest.argmin(), -1)):
        loads = []
        for plain in (False, True):
            sim = placed("Spa", road.track.s[k], 70, plain=plain)
            coast(sim, 1)
            loads.append(sim.force[0, FORCE["load_front"]] + sim.force[0, FORCE["load_rear"]])
        assert sign * (loads[0] - loads[1]) > 0.2 * CAR.mass * GRAVITY


def test_heights_close_over_a_lap_and_vertical_g_stays_believable():
    for name in circuits(CAR):
        road = load_road(name, CAR)
        assert abs(np.sum(np.tan(road.slope)) * road.track.length / len(road.slope)) < 0.5
        assert np.abs(road.crest).max() * 80**2 / GRAVITY < 2.5, name


def test_banking_lets_the_car_corner_harder():
    road = load_road("Jeddah", CAR)
    k = int(np.abs(road.bank).argmax())
    sim = placed("Jeddah", road.track.s[k], 50)
    coast(sim, 1)
    helped = sim.cond[0, COND["bank"]] * road.track.curvature[k]
    assert helped < 0  # the outer edge is the higher one
    assert sim.cond[0, COND["heave"]] > 0


def test_wheels_on_the_kerb_and_the_grass_lose_grip():
    road = load_road("Monza", CAR)
    with_kerb = int(np.flatnonzero(road.kerb)[0])
    without = int(np.flatnonzero(~road.kerb)[100])
    half = 0.5 * CAR.track_width
    grip = lambda k, beyond: _grip("Monza", road.track.s[k], road.track.w_left[k] + beyond)
    assert grip(without, -2 * half) == 1.0
    assert grip(with_kerb, 0.0) == pytest.approx((1 + KERB_GRIP) / 2, abs=0.01)
    assert grip(without, 0.0) == pytest.approx((1 + GRASS_GRIP) / 2, abs=0.01)
    assert grip(without, 3.0) == pytest.approx(GRASS_GRIP, abs=0.01)


def _grip(track, s, lateral):
    sim = placed(track, s + 0.01, 0.0, lateral)
    coast(sim, 1)
    return sim.surface[0]


@pytest.mark.parametrize("beyond, out", [(0.8, False), (1.2, True)])
def test_the_lap_ends_only_when_all_four_wheels_are_over_the_line(beyond, out):
    sim = BatchSim(["Monza"], 1, CAR)
    sim.place(0, s=200, lateral=sim.tracks[0].widths_at(200)[1] + beyond, speed=1.0)
    assert bool(sim.off[0]) == out
    sim.step(np.zeros((1, 2)))
    assert bool(sim.off[0]) == out


def test_drs_opens_only_inside_the_zones():
    zones = circuits(CAR)["Monza"].drs_zones
    sim = BatchSim(["Monza"], 1, CAR)
    for s, inside in ((zones[0][0] + 100, True), (zones[0][1] + 60, False)):
        sim.place(0, s=s, speed=60)
        sim.step(np.array([[0.0, 1.0]]))
        assert bool(sim.drs[0]) == inside
    sim.drs_allowed[:] = False  # a race can forbid it
    sim.place(0, s=zones[0][0] + 100, speed=60)
    sim.step(np.array([[0.0, 1.0]]))
    assert not sim.drs[0]


def test_driver_sees_the_slope_and_the_crests_ahead():
    sim, flat = BatchSim(["Spa"], 1, CAR), BatchSim(["Spa"], 1, CAR, plain=True)
    k = load_road("Spa", CAR).slope.argmax()
    for s in (sim, flat):
        s.place(0, s=s.tracks[0].s[k] - 50, speed=60)
    assert sim.observe().shape == flat.observe().shape
    assert not np.allclose(sim.observe(), flat.observe())


@pytest.mark.parametrize("track", list(circuits(CAR)))
def test_scripted_driver_finishes_a_lap_of_every_current_circuit(track):
    sim = BatchSim([track], 1, CAR)
    driver = CentrelineDriver(sim)
    while sim.laps[0] < 1 and not sim.off[0] and sim.t[0] < 260:
        sim.step(driver.act())
    assert sim.laps[0] == 1 and not sim.off[0], f"off at {sim.s[0]:.0f} m, {sim.v[0] * 3.6:.0f} km/h"
