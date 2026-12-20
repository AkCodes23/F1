"""How long a car stands at its box: most stops are good, some are slow, and now and then a wheel sticks.

[M] 567 stops with a standing time in 23 races of 2024 and 2025 (OpenF1 `stop_duration`, data/local/openf1). Those of 7 s and
more (38) are left out: they hold served penalties and new noses, which the race adds by itself. What remains: median 2.6 s, mean
2.8 s, one in ten above 3.7 s, 6.6% above 4 s. The figures are rounded to 0.1 s, so the table is too.
"""
from __future__ import annotations

import numpy as np

from .pit_crew import crew_luck
from .teams import team_of

SHARES = (0.0, 0.02, 0.10, 0.25, 0.50, 0.75, 0.85, 0.90, 0.95, 0.98, 1.0)   # of all stops...
SECONDS = (1.8, 2.0, 2.2, 2.4, 2.6, 3.0, 3.4, 3.72, 4.26, 5.1, 6.9)         # ...that take at most this long [M]
STUCK_S = 4.0    # from here on something went wrong, such as a wheel that sticks [E]


def standing_time(luck) -> np.ndarray:
    """Seconds for `luck` between 0 and 1."""
    return np.interp(luck, SHARES, SECONDS)


class SlowStops:
    """Call it with a car at the start of its stop. The same race, car and stop always take as long."""

    def __init__(self, race, crews: bool = False):
        """`crews`: those of some teams are quicker than others (pit_crew.py)."""
        self._race, self._crews = race, crews
        self.last = np.full(race.sim.n_cars, np.nan)

    def __call__(self, c: int) -> float:
        luck = np.random.default_rng([self._race.seed, 4, int(c), int(self._race.pits.stops[c])]).random()
        self.last[c] = standing_time(crew_luck(team_of(c, len(self.last)), luck) if self._crews else luck)
        return float(self.last[c])
