"""The expert: a hand-built driver that follows the racing line and its speed plan. It does not learn."""
import numpy as np
import pytest

from f1sim.car.params import CARS
from f1sim.sim.batch import BatchSim
from f1sim.sim.expert import ExpertDriver
from f1sim.track.road import circuits

CAR = CARS["f1-2025"]
ALL = list(circuits(CAR))


def drive(car, tracks, laps=2):
    """(sim, off at, flying laps, ideal laps, trace) with one car per circuit."""
    sim = BatchSim(tracks, len(tracks), car)
    expert, trace = ExpertDriver(sim), []
    while ((sim.laps < laps) & ~sim.off).any() and sim.t.max() < 400:
        sim.step(expert.act())
        trace.append([sim.s.copy(), sim.v.copy(), sim.last_pedal.copy(), expert.offset.copy(), sim.laps.copy(),
                      sim.last_steer.copy(), sim.gear.copy()])
    return sim, expert, np.array(trace)


@pytest.fixture(scope="module", params=["f1", "f1-2025"])
def everywhere(request):
    return drive(request.param, ALL)


def test_it_laps_every_circuit_cleanly_and_close_to_the_ideal_lap(everywhere):
    sim, expert, _ = everywhere
    off = [f"{n} at {sim.s[i]:.0f} m" for i, n in enumerate(ALL) if sim.off[i]]
    assert not off and (sim.laps == 2).sum() >= 1 and (sim.laps >= 2).all()
    ratio = sim.last_lap / expert.ideal_laps
    assert (ratio < 1.08).all(), dict(zip(ALL, ratio.round(3)))
    assert ratio.mean() < 1.05


def test_it_stays_near_the_racing_line(everywhere):
    _, _, trace = everywhere
    flying = trace[:, 4] == 1
    for i, name in enumerate(ALL):
        assert np.abs(trace[flying[:, i], 3, i]).mean() < 0.6, name


def test_it_drives_smoothly(everywhere):
    """No sawing at the wheel: full-lock reversals between samples are not how people drive."""
    _, _, trace = everywhere
    assert np.abs(np.diff(trace[:, 5], axis=0)).mean() < 0.08


def test_it_brakes_in_a_straight_line_then_trails_off_into_the_corner():
    sim, expert, trace = drive("f1-2025", ["Monza"])
    flying = trace[:, 4, 0] == 1
    s, v, pedal = (trace[flying, k, 0] for k in range(3))
    zone = (s > 500) & (s < 1000)  # first chicane
    braking = np.flatnonzero(zone & (pedal < -0.1))
    hardest = pedal[braking].min()
    late = braking[int(0.8 * len(braking)):]
    assert hardest < -0.6 and pedal[late].mean() > 0.75 * hardest  # released gradually towards the apex
    assert pedal[flying.nonzero()[0] - flying.nonzero()[0][0]].max() > 0.99


def test_it_recovers_from_anywhere_on_the_road():
    sim = BatchSim(["Spielberg"], 40, CAR)
    rng, length = np.random.default_rng(0), sim.tracks[0].length
    for c in range(40):
        s = rng.uniform(0, length)
        right, left = sim.tracks[0].widths_at(s)
        sim.place(c, s, rng.uniform(-0.5 * right, 0.5 * left), 0.8 * sim.safe_speed(c, s), rng.normal(0, 0.03))
    expert = ExpertDriver(sim)
    for _ in range(600):
        sim.step(expert.act())
    assert sim.off.mean() <= 0.05
