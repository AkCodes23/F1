"""Flat spots come from real slides and lost grip, not from a full pedal (sim/flat_spots.py)."""
import numpy as np
import pytest

from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import COND
from f1sim.sim.effects import Effect
from f1sim.sim.expert import ExpertDriver
from f1sim.sim.flat_spots import FlatSpotParams, FlatSpots

BRAKE = np.array([[0.0, -1.0]])


class Slippery(Effect):
    """Takes away grip, as cold tyres, water or grass do."""

    def __init__(self, share):
        self.share = share

    def before(self, sim, cond, actions):
        cond[:, [COND["grip_front"], COND["grip_rear"]]] *= self.share


def car(share=1.0, vy=0.0, speed=70.0):
    spots = FlatSpots()
    sim = BatchSim(["Monza"], 1, "f1-2025", plain=True, wearing=True, effects=[Slippery(share), spots])
    sim.free_drive = True
    sim.fit(0, tyre_temp=100)
    sim.place(0, 100.0, speed=speed)
    sim.vy[0] = vy
    return sim, spots


def test_a_full_pedal_on_good_tyres_leaves_them_round():
    sim, spots = car()
    for _ in range(40):
        sim.step(BRAKE)
    assert sim.v[0] < 20 and not spots.flat.any()


def test_braking_far_beyond_a_weak_grip_makes_a_spot():
    sim, spots = car(share=0.4)
    for _ in range(40):
        sim.step(BRAKE)
    assert spots.flat.max() > 0.1 and spots.made.sum() >= 1


def test_a_car_that_slides_with_the_brakes_on_flattens_its_tyres_and_without_them_does_not():
    flat = []
    for pedal in (-1.0, 0.0):
        sim, spots = car(vy=40.0, speed=50.0)
        for _ in range(10):
            sim.step(np.array([[0.0, pedal]]))
        flat.append(spots.flat.max())
    assert flat[0] > 0.05 and flat[1] == 0


def test_a_spot_costs_grip_until_the_tyres_are_changed():
    sim, spots = car()
    sim.step(np.array([[0.0, 0.5]]))
    spots.flat[0] = [1.0, 1.0, 0.0, 0.0]
    cond = np.ones((1, len(COND)))
    spots.before(sim, cond, BRAKE)
    assert cond[0, COND["grip_front"]] == pytest.approx(0.96) and cond[0, COND["grip_rear"]] == 1
    assert spots.shake(sim)[0] > 1
    sim.condition.pit_stop(0, 1)
    cond[:] = 1
    spots.before(sim, cond, BRAKE)
    assert not spots.flat.any() and cond[0, COND["grip_front"]] == 1


def test_a_clean_lap_makes_no_spot_and_changes_nothing():
    laps = []
    for effects in ([], [FlatSpots()]):
        sim = BatchSim(["Spielberg"], 1, "f1-2025", wearing=True, effects=effects)
        sim.fit(0, fuel=20, tyre_temp=95)
        sim.place(0, 0.0)
        driver = ExpertDriver(sim, margin=0.88)
        for _ in range(1600):
            sim.step(driver.act())
        laps.append((float(sim.s[0]), float(sim.v[0])))
    assert laps[0] == laps[1] and not effects[0].made.any()


@pytest.mark.parametrize("bad", [{"energy": 0}, {"grip_full": 0.9}, {"slide_full": 5.0}, {"grip_loss": 1.0}, {"friction": float("nan")}])
def test_impossible_numbers_are_refused(bad):
    with pytest.raises(ValueError):
        FlatSpotParams(**bad)
