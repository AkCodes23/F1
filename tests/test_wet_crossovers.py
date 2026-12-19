"""Which tyre is fastest as the road gets wetter, in ideal laps (sim/weather.py)."""
from dataclasses import dataclass

import numpy as np
import pytest

from f1sim.car.condition_params import ConditionParams
from f1sim.car.dynamic import DynamicCar
from f1sim.car.params import HillsAlong, speed_profile
from f1sim.race.strategy import wet_lap
from f1sim.sim.weather import wet_grip
from f1sim.track.road import load_road
from f1sim.validate import cached_line

DRY_GRIP = [1.0, *np.array(ConditionParams().compound_grip)[3:]]  # medium, intermediate, wet
DEPTHS = np.geomspace(0.01, 6, 22)


@dataclass(frozen=True)
class WetCar(DynamicCar):
    depth: float = 0.0
    tread: int = 0

    def _at(self, name, v):
        value = super()._at(name, v)
        return value if name == "drag" else value * DRY_GRIP[self.tread] * wet_grip(self.depth, v, self.tread)


def crossing(slower_later, faster_later):
    """Lap time, % of the dry one, where the second tyre starts to win."""
    k = int(np.flatnonzero(slower_later > faster_later)[0])
    assert k > 0
    return 50 * (slower_later[k - 1] + slower_later[k])


@pytest.mark.parametrize("circuit", ["Spielberg", "Silverstone"])
def test_tyres_take_over_where_pirelli_says(circuit):
    line, road = cached_line(circuit, DynamicCar()), load_road(circuit, DynamicCar())
    lap = lambda car: speed_profile(line, car, None, HillsAlong(road, line))[2]
    dry = lap(WetCar())
    slick, intermediate, wet = (np.array([lap(WetCar(depth=d, tread=t)) for d in DEPTHS]) / dry for t in range(3))
    for tyre, laps in zip(("medium", "intermediate", "wet"), (slick, intermediate, wet)):  # what the pit strategy believes
        assert np.abs(laps / wet_lap(tyre, DEPTHS) - 1).max() < 0.05
    assert 109 < crossing(slick, intermediate) < 114
    assert 115 < crossing(intermediate, wet) < 121
