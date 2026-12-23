"""Bumps of each circuit in Ride (track/bumps.py)."""
import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.ride import Ride
from f1sim.sim.road_bumps import bump_at, bump_table, road_bump
from f1sim.track.bumps import BUMPS, USUAL, bump_places, bumps_at
from f1sim.track.catalog_v2 import CIRCUITS, WAITING, load_track_v2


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


@pytest.mark.parametrize("name", ("Austin", "Singapore", "Baku", "SaoPaulo", "Monaco"))
def test_bumps_lie_at_the_named_places_and_the_lap_stays_as_rough_as_its_class(name):
    lap, places, size = load_track_v2(name)[0].length, bump_places(name), bumps_at(name)
    table = bump_table([lap], [size], [places])[0]
    at = np.linspace(0, lap, len(table))
    named = np.zeros(len(at), dtype=bool)
    for start, end, height in places:
        assert 0 <= start < end <= lap
        here = (at > start) & (at < end)
        named |= here
        assert 0.6 * height < np.abs(table[here]).max() <= 1.02 * height
    assert table[named].std() > 1.3 * table[~named].std() > 0
    assert table.std() == pytest.approx(size, rel=0.1)
    assert table[0] == pytest.approx(table[-1])


def test_a_circuit_without_named_places_keeps_its_even_road():
    assert bump_places("Monza") == ()
    np.testing.assert_array_equal(bump_table([5793.2], [0.0005], [()]), bump_table([5793.2], [0.0005]))
