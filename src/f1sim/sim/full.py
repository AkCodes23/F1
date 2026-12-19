"""Every optional effect of the car, in the order they need (see each module): one list for the viewer, tests and checks."""
from __future__ import annotations

from .cooling import Cooling
from .damage import Damage
from .effects import Effect
from .garage import Garage
from .power_unit import PowerUnit
from .pressure import Pressures
from .ride import Ride
from .weather import Sky, Weather
from .wheels import Wheels


def all_effects(weather: Weather = Weather(), seed: int = 0) -> list[Effect]:
    """New effects for one BatchSim or Race with wearing=True."""
    return [Garage(), Sky(weather, seed=seed), PowerUnit(), Cooling(), Pressures(), Wheels(),
            Damage(seed=seed), Ride()]
