"""Ride height, aero balance, pitch, roll, kerbs and porpoising (sim/ride.py).

Most tests use a rig: the car stays where it is at one speed, and only the effect is stepped.
"""
from dataclasses import replace

import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import COND, FORCE, NEUTRAL
from f1sim.sim.effects import Effect
from f1sim.sim.ride import STANDARD, Ride, RideParams, road_bump
from f1sim.sim.telemetry import Telemetry
from f1sim.track.road import KERB_WIDTH_M

CAR = "f1-2025"
LOW = replace(STANDARD, static_front=0.022, static_rear=0.038, porpoising=True)  # runs in the stall at 85 m/s


def rig(params=STANDARD, speed=55.0, plain=True, n=1, **place):
    ride = Ride(params)
    sim = BatchSim(["Monza"], n, CAR, plain=plain, effects=[ride])
    sim.free_drive = True
    for c in range(n):
        sim.place(c, **{"s": 0.0, "speed": speed, **place})
    return sim, ride


def hold(sim, ride, seconds=3.0):
    """Step the effect alone. Returns heights in mm and `cond`, one row per control step, of car 0."""
    heights, conds = [], []
    for _ in range(int(round(seconds / sim.dt))):
        cond = np.tile(NEUTRAL, (sim.n_cars, 1))
        ride.before(sim, cond, np.zeros((sim.n_cars, 2)))
        heights.append(1e3 * ride.height[0])
        conds.append(cond[0])
    return np.array(heights), np.array(conds)


def swing(heights, seconds=1.0):
    """Largest peak-to-peak of front or rear over the last part, mm."""
    return np.ptp(heights[-int(20 * seconds):], axis=0).max()


def nudge(ride):
    ride.body[:, :2] += 0.002


def test_nothing_changes_in_the_reference_state():
    sim, ride = rig(speed=STANDARD.reference_speed)
    _, conds = hold(sim, ride)
    assert conds == pytest.approx(np.tile(NEUTRAL, (len(conds), 1)), abs=1e-6)
    assert ride.balance[0] == pytest.approx(sim.car.aero_front, abs=1e-6)


@pytest.mark.parametrize("speed, front, rear", [(0, 34.0, 60.0), (55, 29.0, 50.5), (85, 21.4, 35.3), (95, 18.1, 28.7)])
def test_heights_fall_with_speed_as_worked_out_by_hand(speed, front, rear):
    sim, ride = rig(speed=speed)
    assert 1e3 * ride.height[0] == pytest.approx([front, rear], abs=0.3)
    heights, _ = hold(sim, ride)
    assert heights[-1] == pytest.approx([front, rear], abs=0.3)


def test_braking_lowers_the_nose_and_moves_downforce_forward():
    sim, ride = rig(speed=85.0)
    hold(sim, ride, 1.0)
    steady, pitch = ride.balance[0], ride.height[0, 1] - ride.height[0, 0]
    sim.force[0, FORCE["ax"]] = -5 * 9.81
    heights, conds = hold(sim, ride)
    assert heights[-1] == pytest.approx([17.7, 41.6], abs=0.3)
    assert ride.balance[0] == pytest.approx(0.443, abs=0.003) and ride.balance[0] > steady + 0.005
    assert ride.height[0, 1] - ride.height[0, 0] > pitch + 0.005
    assert conds[-1, COND["heave"]] == pytest.approx(0, abs=0.01)  # settled: the tyres carry what the car motion says


def test_traction_does_the_opposite():
    sim, ride = rig(speed=40.0)
    before = ride.height[0].copy()
    sim.force[0, FORCE["ax"]] = 10.0
    hold(sim, ride)
    assert ride.height[0, 0] > before[0] and ride.height[0, 1] < before[1]


def test_floor_stalls_when_too_low():
    """Lower first gains downforce, then loses it."""
    lift = []
    for static in (0.034, 0.031, 0.020):
        _, ride = rig(replace(STANDARD, static_front=static), speed=85.0)
        lift.append(ride.lift[0, 0])
    assert lift[1] > lift[0] > lift[2]


@pytest.mark.parametrize("params", [STANDARD, replace(LOW, porpoising=False), replace(LOW, flow_lag=0.0)])
def test_bouncing_dies_out_when_the_flow_answers_at_once(params):
    sim, ride = rig(params, speed=85.0)
    nudge(ride)
    heights, _ = hold(sim, ride)
    off = np.abs(heights - heights[-1]).max(axis=1)
    assert off[:10].max() > off[20:30].max() > off[40:50].max()
    assert swing(heights, 0.5) < 0.05


@pytest.mark.parametrize("params, speed, bounces", [
    (LOW, 85.0, True),
    (LOW, 55.0, False),                                                       # slower
    (replace(STANDARD, porpoising=True), 85.0, False),                        # higher
    (replace(LOW, stiff_front=2250e3, stiff_rear=1500e3), 85.0, False),       # stiffer
])
def test_porpoising_needs_speed_and_a_low_soft_car(params, speed, bounces):
    sim, ride = rig(params, speed=speed)
    nudge(ride)
    heights, _ = hold(sim, ride, 5.0)
    assert (swing(heights) > 2.0) if bounces else (swing(heights) < 0.1)
    assert np.isfinite(heights).all() and np.abs(heights).max() < 100  # grows to a limit, not without end


def test_porpoising_is_off_unless_asked_for():
    assert not STANDARD.porpoising


def test_a_car_on_its_plank_drags_and_carries_less_on_its_tyres():
    sim, ride = rig(replace(STANDARD, static_front=0.010), speed=85.0)
    _, conds = hold(sim, ride)
    assert ride.touching[0, 0] > 0 and ride.touching[0, 1] == 0
    assert conds[-1, COND["drag"]] > 1
    assert conds[-1, COND["heave"]] < 0


def test_roll_leaks_the_floor_the_same_way_to_both_sides_and_can_be_switched_off():
    lift = {}
    for side, params in ((0, STANDARD), (1, STANDARD), (-1, STANDARD), (2, replace(STANDARD, roll=False))):
        sim, ride = rig(params, speed=70.0)
        sim.force[0, FORCE["ay"]] = 40.0 * np.sign(side)
        hold(sim, ride)
        lift[side] = ride.lift[0].copy()
        assert np.sign(ride.roll[0]) == (0 if side == 2 else side)
    assert (lift[1] < lift[0]).all() and lift[1] == pytest.approx(lift[-1])
    assert lift[2] == pytest.approx(lift[0])


def on_kerb(params=STANDARD, speed=50.0):
    """Left wheels in the middle of a kerb that goes on for a while, body still at its height on the road."""
    probe = BatchSim(["Monza"], 1, CAR)
    kerb = probe._kerb[0, : probe._n[0]]
    middle = next(i for i in range(10, len(kerb) - 10) if kerb[i - 8:i + 9].all())
    s = probe.tracks[0].s[middle]
    left = probe.tracks[0].widths_at(s)[1]
    return rig(params, speed, plain=False, s=s, lateral=left + KERB_WIDTH_M / 2 - probe.car.track_width / 2)


def test_a_kerb_strike_upsets_the_car_and_settles_again():
    sim, ride = on_kerb()
    start = 1e3 * ride.height[0]
    up, conds = hold(sim, ride)
    assert np.abs(conds[:10, COND["heave"]]).max() > 2
    assert swing(up, 0.5) < 0.05 and (up[-1] > start + 4).all() and (up[-1] < start + 12).all()
    assert conds[-1, COND["heave"]] == pytest.approx(0, abs=0.05)
    sim.lateral[0] = 0.0
    down, _ = hold(sim, ride)
    assert down[-1] == pytest.approx(start, abs=0.05)


def test_a_kerb_hits_harder_at_speed():
    hits = []
    for speed in (15.0, 50.0):
        _, conds = hold(*on_kerb(speed=speed), 1.0)
        hits.append(np.abs(conds[:, COND["heave"]]).max())
    assert hits[1] > 1.2 * hits[0]


def test_kerbs_can_be_switched_off():
    sim, ride = on_kerb(replace(STANDARD, kerbs=False))
    heights, _ = hold(sim, ride, 0.5)
    assert swing(heights, 0.5) < 1e-3


def test_road_bumps_are_off_by_default_and_the_same_every_lap():
    assert STANDARD.roughness == 0
    assert road_bump(0.0, 5793.0, 0.001) == pytest.approx(road_bump(5793.0, 5793.0, 0.001), abs=1e-9)
    traces = []
    for roughness in (0.0, 0.001, 0.001):
        sim, ride = rig(replace(STANDARD, roughness=roughness), speed=70.0)
        for _ in range(40):
            sim.step(np.array([[0.0, 0.3]]))
            traces.append(ride.height[0].copy())
    smooth, rough, again = np.array(traces).reshape(3, 40, 2)
    assert (rough == again).all() and not np.allclose(rough, smooth, atol=1e-5)


@pytest.mark.parametrize("change", [
    {"stiff_front": 0}, {"damp_rear": -1}, {"best_front": float("nan")}, {"floor_share": 1.0}, {"roughness": -0.001},
    {"stall_sharpness": 0.5}, {"static_front": 0.005}, {"flow_lag": -1}, {"reference_speed": 0}])
def test_bad_parameters_are_rejected(change):
    with pytest.raises(ValueError):
        RideParams(**change)


def test_a_plank_too_stiff_for_the_time_step_is_rejected():
    with pytest.raises(ValueError, match="plank_stiff"):
        rig(replace(STANDARD, plank_stiff=1e8))


def test_cars_do_not_influence_each_other():
    sim, ride = rig(LOW, n=3)
    for c, speed in enumerate((20.0, 60.0, 85.0)):
        sim.place(c, s=0.0, speed=speed)
    hold(sim, ride, 1.0)
    for c, speed in enumerate((20.0, 60.0, 85.0)):
        alone, one = rig(LOW, speed=speed)
        hold(alone, one, 1.0)
        assert one.height[0] == pytest.approx(ride.height[c], abs=1e-12)


def drive(effects, seconds=3.0):
    sim = BatchSim(["Monza"], 2, CAR, effects=effects)
    for c in range(2):
        sim.place(c, s=100.0, speed=60.0)
    for k in range(int(seconds * 20)):
        sim.step(np.array([[0.0, 1.0], [0.05, -0.5 if k % 20 > 10 else 0.8]]))
    return sim


def test_a_simulation_without_the_effect_is_unchanged():
    before = drive(())
    with_ride = drive([Ride()])
    after, idle = drive(()), drive([Effect()])
    for name in ("x", "y", "v", "vy", "yaw_rate", "force"):
        assert (getattr(before, name) == getattr(after, name)).all()
        assert (getattr(before, name) == getattr(idle, name)).all()
    assert not (before.x == with_ride.x).all()


@pytest.mark.parametrize("params", [STANDARD, replace(LOW, roughness=0.002)])
def test_any_driving_stays_finite(params):
    ride = Ride(params)
    sim = BatchSim(["Monza"], 8, CAR, effects=[ride])
    sim.free_drive = True
    for c in range(8):
        sim.place(c, s=400.0 * c, speed=12.0 * c)
    rng = np.random.default_rng(0)
    for _ in range(300):
        sim.step(rng.uniform(-1, 1, (8, 2)))
        assert np.isfinite(sim.force).all() and np.isfinite(ride.body).all()
        assert (ride.height > -0.05).all() and (ride.height < 0.25).all()


def test_telemetry_reports_the_body():
    sim, _ = rig(speed=60.0)
    telemetry = Telemetry(sim)
    for _ in range(3):
        sim.step(np.array([[0.0, 0.5]]))
        telemetry.record()
    row = dict(zip(telemetry._column, telemetry._rows[0][-1]))
    assert 20 < row["ride_height_front"] < 34 < row["ride_height_rear"] < 60
    assert 0 < row["pitch"] < 1 and abs(row["roll"]) < 0.1
    assert 40 < row["aero_balance"] < 48 and row["plank_load"] == 0


def test_a_car_with_more_downforce_rides_as_high_because_its_springs_are_stiffer():
    from f1sim.car.params import CARS
    heights = []
    for name in ("f1-2025", "f1-2025-calibrated"):
        ride = Ride()
        sim = BatchSim(["Monza"], 1, CARS[name], effects=[ride])
        sim.place(0, 100.0, 0.0, 85.0, 0.0)
        heights.append(ride.height[0].copy())
    assert heights[1] == pytest.approx(heights[0], abs=1e-3)
