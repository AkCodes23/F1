"""A car that rejoins from the pits stays inside the track limits in the first corner, where its path crosses the road to the apex."""
import numpy as np
import pytest

from f1sim.race.sessions import RealSimulator, field_of, new_entries
from f1sim.sim.limits import metres_beyond


@pytest.mark.parametrize("track, bend", [("Budapest", (530, 720)), ("Singapore", (505, 640))])
def test_a_car_from_the_pits_does_not_cut_or_miss_the_first_corner(track, bend):
    race, control, drivers = RealSimulator(field_of(new_entries(3), 1))._open(track, [0, 1, 2], 2, 1)
    sim, stopped, most = race.sim, np.zeros(3, dtype=bool), -9.0
    while not race.finished and race.t < 400:
        race.step(drivers.act())
        control.update()
        stopped |= race.pits.inside
        here = stopped & (sim.s > bend[0]) & (sim.s < bend[1]) & ~race.pits.inside
        if here.any():
            most = max(most, metres_beyond(sim)[here].max())
    assert stopped.any() and -9.0 < most < 1.0
