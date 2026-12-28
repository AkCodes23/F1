"""A car that overtook or was overtaken goes back to its line in time, or takes the next bend where it is."""
import numpy as np
import pytest

from f1sim.race.conduct import RacingDrivers
from f1sim.race.control import RaceControl
from f1sim.race.full_race import full_race
from f1sim.race.paths import LEFT, LINE, RIGHT


def turned(path, braking, before):
    """Highest angle to the road (degrees) of a car that comes down a straight of Imola on `path` and may go back to its line `before`
    seconds ahead of the braking point at `braking`."""
    race = full_race("Imola", 1, 12)
    race.pits.own_call[:] = True
    drivers = RacingDrivers(race, RaceControl(race), pace=np.array([0.975]), fast=True)
    drivers._choose = lambda c, others, ahead: path if race.t < start + 1.0 else LINE
    sim, plan = race.sim, drivers.expert.plans[path]
    station = plan.line.station_s
    s = braking - (before + 1.0) * plan.speed[np.searchsorted(station, braking)]
    race.place(0, 2 * race.sim.tracks[0].length + s, float(drivers.paths.lateral(path, s)), float(plan.speed[np.searchsorted(station, s)]))
    drivers.expert.path[0], start, angle = path, race.t, 0.0
    while race.t < start + before + 5.0:
        race.step(drivers.act())
        off = sim.heading[0] - sim._theta[0, sim.near[0]]
        angle = max(angle, abs(np.degrees(np.angle(np.exp(1j * off)))))
    return angle


@pytest.mark.parametrize("path, braking, before", [(LEFT, 801.0, 0.6), (LEFT, 801.0, 1.0), (RIGHT, 3480.0, 1.3)])
def test_a_late_way_back_to_the_line_does_not_end_in_a_spin(path, braking, before):
    assert turned(path, braking, before) < 45.0
