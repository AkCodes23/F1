"""Help with pedals and steering for a person who drives with keys."""
from collections import deque
from copy import deepcopy

import numpy as np
import pytest

from f1sim.sim.dynamics import FORCE
from f1sim.viewer.driving_help import EXPERT, LEVELS, RAW, SENSITIVITY, STANDARD, USUAL, Hands, after, sensitivity_from
from f1sim.viewer.grand_prix import RaceSession

SPIN = np.radians(20)


@pytest.fixture(scope="module")
def alone():
    """One car that has driven a little, and a straight piece of its road."""
    session = RaceSession("Spielberg", 1, 3)
    while session.race.t < 8:
        session.step()
    track = session.sim.tracks[0]
    bends = np.abs(track.curvature)
    straight = track.s[min(range(len(bends)), key=lambda k: bends[np.arange(k, k + 60) % len(bends)].max())]
    return session.sim, float(straight)


def held(alone, kmh, keys, level, seconds=1.5, sensitivity=USUAL):
    """(largest angle between where the car points and goes, pedal of the last step) with these keys down from a straight run."""
    sim, straight = alone
    sim.carry(0, *sim.tracks[0].pose_at(straight, 0.0), kmh / 3.6)
    hands, slide = Hands(), 0.0
    for _ in range(int(seconds / sim.dt)):
        sim.step(np.array([hands.drive(keys, None, sim, 0, 1.0, level, sensitivity)]))
        slide = max(slide, abs(float(np.arctan2(sim.vy[0], max(sim.v[0], 1.0)))))
    return slide, float(sim.last_pedal[0])


@pytest.mark.parametrize("kmh", [80, 150, 250, 310])
@pytest.mark.parametrize("pedal", [{"throttle"}, set(), {"brake"}])
def test_keys_that_stay_down_do_not_spin_the_car_with_help(alone, kmh, pedal):
    assert held(alone, kmh, {"left"} | pedal, STANDARD)[0] < SPIN
    assert held(alone, kmh, {"right"} | pedal, STANDARD)[0] < SPIN


@pytest.fixture
def wide(alone):
    """The same road with asphalt as far as the eye can see: whoever steers for a second would be on the grass otherwise."""
    sim, straight = alone
    before = sim._wr, sim._wl
    sim._wr, sim._wl = sim._wr + 800, sim._wl + 800
    yield sim, straight
    sim._wr, sim._wl = before


@pytest.mark.parametrize("kmh", [150, 200, 250, 300])
def test_the_other_steering_key_turns_the_car_the_other_way_soon(wide, kmh):
    sim, straight = wide
    sim.carry(0, *sim.tracks[0].pose_at(straight, 0.0), kmh / 3.6)
    hands, grip, waited, slide = Hands(), float(sim.car.grip(kmh / 3.6)), 0.0, 0.0
    for _ in range(int(0.8 / sim.dt)):
        sim.step(np.array([hands.drive({"left"}, None, sim, 0, 1.0, STANDARD)]))
    while sim.force[0, FORCE["ay"]] > -0.6 * grip and waited < 1:
        sim.step(np.array([hands.drive({"right"}, None, sim, 0, 1.0, STANDARD)]))
        waited += sim.dt
        slide = max(slide, abs(float(np.arctan2(sim.vy[0], sim.v[0]))))
    assert 0.35 < waited <= 0.55 and slide < SPIN     # 0.25 s felt like a jerk to the person who drove it


def stopping(wide, keys):
    """Metres from 310 to 100 km/h, with tyres and discs as they are now."""
    sim, straight = deepcopy(wide)
    sim.carry(0, *sim.tracks[0].pose_at(straight, 0.0), 310 / 3.6)
    hands, metres, steps = Hands(), 0.0, 0
    while sim.v[0] > 100 / 3.6 and steps < 200:
        metres, steps = metres + sim.v[0] * sim.dt, steps + 1
        sim.step(np.array([hands.drive(keys, None, sim, 0, 1.0, STANDARD)]))
    return metres


def test_the_brakes_stay_strong_while_the_car_is_steered(wide):
    alone_, steered = stopping(wide, {"brake"}), stopping(wide, {"brake", "left"})
    assert alone_ < 115 and steered < 1.6 * alone_


@pytest.mark.parametrize("kmh", [130, 200, 300])
def test_the_car_turns_while_it_brakes(wide, kmh):
    """With the brakes down first and then a steering key, most of the grip goes into the bend."""
    sim, straight = deepcopy(wide)
    sim.carry(0, *sim.tracks[0].pose_at(straight, 0.0), kmh / 3.6)
    hands, bent = Hands(), []
    for step in range(26):
        sim.step(np.array([hands.drive({"brake"} if step < 8 else {"brake", "left"}, None, sim, 0, 1.0, STANDARD)]))
        bent.append(sim.force[0, FORCE["ay"]] / float(sim.car.grip(sim.v[0])))
    assert np.mean(bent[-10:]) > 0.65     # 0.5 was too little to get round a corner


@pytest.mark.parametrize("before, keys", [(set(), {"left"}), ({"right"}, {"left"}), ({"left"}, set())])
def test_a_held_key_turns_the_wheel_bit_by_bit(alone, before, keys):
    hands = Hands()
    turn = lambda held, steps: [hands.drive(held, None, alone[0], 0, 1.0, EXPERT)[0] for _ in range(steps)]
    way = np.diff([turn(before, 40)[-1], *turn(keys, 40)])
    assert abs(way[0]) < 0.6 * np.abs(way).max()                    # it starts gently
    assert np.abs(way).max() < 0.3 and (np.abs(way[-10:]) < 0.01).all()     # never jumps, and arrives softly


@pytest.mark.parametrize("level", LEVELS)
def test_a_higher_sensitivity_turns_the_wheel_faster_but_not_further(alone, level):
    hands = [Hands() for _ in SENSITIVITY]
    turned = np.array([[h.drive({"left"}, None, alone[0], 0, 1.0, level, k + 1)[0] for k, h in enumerate(hands)] for _ in range(60)])
    assert (np.diff(turned[1]) > 0).all() and np.ptp(turned[-1]) < 0.01
    usual = Hands()
    assert [usual.drive({"left"}, None, alone[0], 0, 1.0, level)[0] for _ in range(60)] == list(turned[:, USUAL - 1])


@pytest.mark.parametrize("saved, used", [(1, 1), (5, 5), (0, USUAL), (6, USUAL), (None, USUAL), ("4", USUAL), (True, USUAL)])
def test_a_saved_sensitivity_that_does_not_exist_is_ignored(saved, used):
    assert sensitivity_from(saved) == used


@pytest.mark.parametrize("sensitivity", [1, len(SENSITIVITY)])
@pytest.mark.parametrize("kmh", [80, 150, 250, 310])
def test_no_sensitivity_makes_held_keys_spin_the_car(alone, kmh, sensitivity):
    for pedal in ({"throttle"}, set(), {"brake"}):
        assert held(alone, kmh, {"left"} | pedal, STANDARD, sensitivity=sensitivity)[0] < SPIN


@pytest.mark.parametrize("level", LEVELS)
def test_a_finger_left_on_the_throttle_does_not_take_the_brakes_away(alone, level):
    assert Hands().drive({"throttle", "brake"}, None, alone[0], 0, 1.0, level) == Hands().drive({"brake"}, None, alone[0], 0, 1.0, level)


def test_a_tap_steers_less_than_a_held_key(alone):
    tap, hold = Hands(), Hands()
    first = tap.drive({"left"}, None, alone[0], 0, 1.0, EXPERT)[0]
    for _ in range(20):
        held_ = hold.drive({"left"}, None, alone[0], 0, 1.0, EXPERT)[0]
    assert 0 < first <= 0.2 and held_ > 0.98


def test_without_help_they_do(alone):
    assert held(alone, 150, {"left", "throttle"}, RAW)[0] > SPIN


def test_the_help_leaves_the_straights_alone(alone):
    assert held(alone, 250, {"throttle"}, STANDARD)[1] >= 0.999
    assert held(alone, 250, {"brake"}, STANDARD, 0.3)[1] < -0.5


def test_raw_is_what_the_keys_say(alone):
    sim, hands = alone[0], Hands()
    assert hands.drive({"throttle"}, None, sim, 0, 1.0, RAW)[1] == 1.0
    assert hands.drive(set(), (0.3, -0.7), sim, 0, 1.0, RAW) == (0.3, -0.7)
    assert hands.steer == 0.3   # the keys go on from where the stick was
    gentle = Hands()
    assert 0 < gentle.drive({"throttle"}, None, sim, 0, 1.0, EXPERT)[1] < 1


def test_the_levels_go_round_and_others_are_refused(alone):
    assert [after(level) for level in LEVELS] == [EXPERT, RAW, STANDARD]
    with pytest.raises(ValueError):
        Hands().drive(set(), None, alone[0], 0, 1.0, "none")


def lap_with_keys(circuit, seed, level, sensitivity=USUAL):
    """Share of a lap that a program drives before it spins or leaves the road. It has keys alone, sees everything 0.1 s late and
    keeps 9% more in hand than the drivers of a race."""
    session = RaceSession(circuit, 1, 3, seed=seed)
    race, sim, drivers, hands, seen = session.race, session.sim, session.drivers, Hands(), deque()
    race.pits.own_call[0] = True
    drivers.pace[0] = 0.88
    begin, length = race.distance[0], sim.tracks[0].length
    while race.distance[0] - begin < length and race.t < 200:
        actions = drivers.act()
        seen.append(actions[0].copy())
        steer, pedal = seen.popleft() if len(seen) > 2 else seen[0]
        turn, keys = steer - sim.last_steer[0], set()
        if turn > 0.05 or abs(turn) <= 0.05 and steer > 0.1:
            keys.add("left")
        elif turn < -0.05 or steer < -0.1:
            keys.add("right")
        if pedal > 0.35 * min(1.0, float(sim.car.traction_pedal(max(float(sim.v[0]), 1.0), 0.95))):
            keys.add("throttle")
        elif pedal < -0.12:
            keys.add("brake")
        actions[0] = hands.drive(keys, None, sim, 0, float(drivers.felt[0]), level, sensitivity)
        race.step(drivers.launched(actions, 0))
        session.control.update()
        if race.out[0] or sim.v[0] > 8 and abs(np.arctan2(sim.vy[0], sim.v[0])) > SPIN:
            break
    return (race.distance[0] - begin) / length


@pytest.mark.slow
@pytest.mark.parametrize("circuit", ["Spielberg", "Monza"])
def test_a_lap_can_be_driven_with_keys_alone(circuit):
    """Over six circuits it finishes 34 of 36 laps, so one lap alone says little."""
    assert sum(lap_with_keys(circuit, seed, STANDARD) >= 1 for seed in range(3)) >= 2 and lap_with_keys(circuit, 0, RAW) < 0.5
