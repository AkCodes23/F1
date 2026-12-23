"""Help with pedals and steering for a person who drives with keys."""
from collections import deque

import numpy as np
import pytest

from f1sim.viewer.driving_help import EXPERT, LEVELS, RAW, STANDARD, Hands, after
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


def held(alone, kmh, keys, level, seconds=1.5):
    """(largest angle between where the car points and goes, pedal of the last step) with these keys down from a straight run."""
    sim, straight = alone
    sim.carry(0, *sim.tracks[0].pose_at(straight, 0.0), kmh / 3.6)
    hands, slide = Hands(), 0.0
    for _ in range(int(seconds / sim.dt)):
        sim.step(np.array([hands.drive(keys, None, sim, 0, 1.0, level)]))
        slide = max(slide, abs(float(np.arctan2(sim.vy[0], max(sim.v[0], 1.0)))))
    return slide, float(sim.last_pedal[0])


@pytest.mark.parametrize("kmh", [80, 150, 250, 310])
@pytest.mark.parametrize("pedal", [{"throttle"}, set(), {"brake"}])
def test_keys_that_stay_down_do_not_spin_the_car_with_help(alone, kmh, pedal):
    assert held(alone, kmh, {"left"} | pedal, STANDARD)[0] < SPIN
    assert held(alone, kmh, {"right"} | pedal, STANDARD)[0] < SPIN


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


def lap_with_keys(circuit, seed, level):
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
        actions[0] = hands.drive(keys, None, sim, 0, float(drivers.felt[0]), level)
        race.step(drivers.launched(actions, 0))
        session.control.update()
        if race.out[0] or sim.v[0] > 8 and abs(np.arctan2(sim.vy[0], sim.v[0])) > SPIN:
            break
    return (race.distance[0] - begin) / length


@pytest.mark.slow
@pytest.mark.parametrize("circuit", ["Spielberg", "Monza"])
def test_a_lap_can_be_driven_with_keys_alone(circuit):
    assert lap_with_keys(circuit, 0, STANDARD) >= 1 and lap_with_keys(circuit, 0, RAW) < 0.5
