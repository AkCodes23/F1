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
    dry_grip: tuple[float, ...] = tuple(DRY_GRIP)

    def _at(self, name, v):
        value = super()._at(name, v)
        return value if name == "drag" else value * self.dry_grip[self.tread] * wet_grip(self.depth, v, self.tread)


# TREADED_GRIP was fitted to the mean of these (docs/CALIBRATION.md); single circuits lie up to 3% of a lap apart
FITTED_ON = ("Spielberg", "Silverstone", "Melbourne", "Spa", "Monza", "SaoPaulo", "Montreal", "Suzuka")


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


def test_the_corrected_car_changes_tyres_there_too():
    """It holds less than "f1-2025", so the same water costs it more time, and its treaded tyres have a grip of their own."""
    from dataclasses import fields

    from f1sim.car.compounds import TREADED_GRIP
    from f1sim.car.race_car import CORRECTED, race_car
    from f1sim.realism.lap import CACHE, REAL_MARGIN_M
    from f1sim.track.fast_line import cached_fast_line
    from f1sim.track.road import least_margin

    def between(slower_later, faster_later):
        """As `crossing`, but at the very depth where the two are equal: the steps of DEPTHS are up to 4% of a lap apart."""
        lead = slower_later - faster_later
        k = int(np.flatnonzero(lead > 0)[0])
        return 100 * float(np.interp(0, lead[k - 1:k + 1], slower_later[k - 1:k + 1]))

    found = []
    for circuit in FITTED_ON:
        car = race_car(CORRECTED, circuit)
        same = {f.name: getattr(car, f.name) for f in fields(DynamicCar) if f.init}
        road = load_road(circuit, car)
        line = cached_fast_line(road, car, least_margin(circuit, REAL_MARGIN_M), CACHE)
        laps = np.array([[speed_profile(line, WetCar(**same, depth=d, tread=t, dry_grip=(1.0, *TREADED_GRIP)), None, HillsAlong(road, line))[2]
                          for d in DEPTHS] for t in range(3)])
        dry = speed_profile(line, WetCar(**same), None, HillsAlong(road, line))[2]
        slick, intermediate, wet = laps / dry
        found.append((between(slick, intermediate), between(intermediate, wet)))
    first, second = np.mean(found, axis=0)
    assert 110 < first < 112 and 117 < second < 119
