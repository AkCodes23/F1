"""The strip beside the road: sim/limits.py and what uses it."""
import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.limits import RUN_OFF_SHARE, lost
from f1sim.viewer.session import HumanSession

CAR = "f1-2025-calibrated"


def put(sim, share):
    """Place the car beside the road, its middle `share` of the road's width past the left line."""
    sim.place(0, s=300.0)
    sim.place(0, 300.0, sim.left[0] + share * (sim.left[0] + sim.right[0]), 20.0)


@pytest.mark.parametrize("share, strike, over", [(0.02, False, False), (0.20, True, False), (0.30, True, True)])
def test_a_quarter_of_the_road_beside_it_may_be_used_but_counts_as_leaving_it(share, strike, over):
    sim = BatchSim(["Spielberg"], 1, CAR)
    put(sim, share)
    assert bool(sim.off[0]) == strike and bool(lost(sim)[0]) == over


def test_the_simple_car_still_ends_at_the_line():
    sim = BatchSim(["Spielberg"], 1, "f1")
    put(sim, 0.1)
    assert sim.off[0] and lost(sim)[0]


def test_your_car_drives_on_over_the_strip_but_the_lap_does_not_count():
    session = HumanSession("Spielberg", CAR)
    put(session.sim, 0.2)
    for _ in range(3):
        session.step(set())
    assert session.resets == 0 and session.sim.v[0] > 5
    assert not session.telemetry._timing[0].marks
    put(session.sim, RUN_OFF_SHARE + 0.1)
    session.step(set())
    assert session.resets == 1 and not session.sim.off[0]
