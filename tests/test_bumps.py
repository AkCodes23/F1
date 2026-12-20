"""Bumps of each circuit in Ride (track/bumps.py)."""
import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.ride import Ride
from f1sim.sim.road_bumps import bump_at, bump_table, road_bump
from f1sim.track.bumps import BUMPS, USUAL, bumps_at
from f1sim.track.catalog_v2 import CIRCUITS, WAITING


def shaken(track, bumps):
    """Height of the front axle (mm) over two seconds at a steady 70 m/s."""
    ride = Ride(bumps=bumps)
    sim = BatchSim([track], 1, "f1-2025", effects=[ride])
    sim.place(0, 100.0, speed=70.0)
    seen = []
    for _ in range(40):
        sim.s[0] = (sim.s[0] + 3.5) % sim.tracks[0].length
        ride.before(sim, sim.cond.copy(), np.zeros((1, 2)))
        seen.append(1e3 * ride.height[0, 0])
    return np.array(seen)


def test_every_figure_belongs_to_a_circuit_and_is_believable():
    assert set(BUMPS) <= set(CIRCUITS) | set(WAITING)
    for name in (*CIRCUITS, *WAITING):
        assert 0 < bumps_at(name) <= 0.002
    assert bumps_at("Monza") == USUAL < bumps_at("Monaco") < bumps_at("Austin")


def test_without_bumps_the_road_is_smooth_as_before():
    assert np.array_equal(shaken("Monza", None), shaken("Monza", lambda name: 0.0))


def test_the_car_moves_more_on_a_bumpier_circuit():
    smooth, usual, bumpy = (shaken("Monza", b).std() for b in (None, bumps_at, lambda name: 0.0013))
    assert smooth < usual < bumpy


def test_two_circuits_in_one_simulation_keep_their_own_roughness():
    ride = Ride(bumps=bumps_at)
    BatchSim(["Monza", "Austin"], 2, "f1-2025", effects=[ride])
    assert np.abs(ride._build.bumps).max(axis=1) == pytest.approx([m * bumps_at(k) for k, m in (("Monza", 2.29), ("Austin", 2.29))], rel=0.1)


def test_the_table_is_the_same_road():
    lap = 5793.2
    table = bump_table([lap], [0.001])[0]
    for place in (0.0, 0.1, 1234.567, lap - 0.01, lap + 1.5, -1.6):
        assert bump_at(table, place, lap) == pytest.approx(road_bump(place, lap, 0.001), abs=1.5e-5)
