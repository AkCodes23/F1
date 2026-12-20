"""Wing level per circuit, measured from the drag in real laps (car/wings.py)."""
from dataclasses import replace

import pytest

from f1sim.car.dynamic import AIR_DENSITY
from f1sim.car.params import CARS
from f1sim.car.wings import DRAG_AREA, at_circuit, wing_level
from f1sim.track.catalog_v2 import WAITING
from f1sim.track.road import circuits

CAR = replace(CARS["f1-2025"], power=625e3, drag_area=1.40, drs_drag=0.78)


def test_every_circuit_has_a_drag():
    assert set(DRAG_AREA) == set(circuits(CAR)) | set(WAITING)


def test_monza_has_the_least_wing_and_budapest_much():
    levels = {name: wing_level(CAR, name) for name in DRAG_AREA}
    assert min(levels, key=levels.get) == "Monza" and levels["Monza"] < -0.6
    assert levels["Budapest"] > 0.2


@pytest.mark.parametrize("name", list(DRAG_AREA))
def test_the_car_gets_the_measured_drag(name):
    assert at_circuit(CAR, name).drag_area == pytest.approx(DRAG_AREA[name], abs=0.005)


def test_downforce_agrees_with_what_cornering_in_the_real_laps_gave():
    """4.8 (4.5-5.0) at Monza and 5.9 (5.6-6.3) in Budapest, from docs/CALIBRATION.md; drag was not used for those."""
    assert 4.5 < at_circuit(CAR, "Monza").lift_area < 5.0
    assert 5.6 < at_circuit(CAR, "Budapest").lift_area < 6.3


def test_thin_air_needs_more_wing_for_the_same_drag_force():
    thin = 0.93 * AIR_DENSITY
    car = at_circuit(CAR, "Spielberg", density=thin)
    assert car.drag_area * thin == pytest.approx(DRAG_AREA["Spielberg"] * AIR_DENSITY, rel=0.005)
    assert car.lift_area > at_circuit(CAR, "Spielberg").lift_area


def test_the_level_stays_within_what_a_team_can_fit():
    draggy = replace(CAR, drag_area=3.0)
    assert wing_level(draggy, "Monza") == -1.0


def test_an_unknown_circuit_and_a_simple_car_are_refused():
    with pytest.raises(KeyError):
        at_circuit(CAR, "Atlantis")
    with pytest.raises(ValueError):
        at_circuit(CARS["f1"], "Monza")
