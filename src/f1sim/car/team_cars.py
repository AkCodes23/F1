"""How the cars of eight teams differed in 2025, as shares of the corrected car: drag, downforce at low and at high speed, power
and tyre wear, and how far the second driver of each team was from the first.

    car = race_car("f1-2025-calibrated", "Monza"); TEAM_CARS["Williams"].downforce(60.0)

Where the numbers come from (docs/TEAMS.md has the method, the check and what failed):
  [M] all times of 23 qualifying sessions of 2025 (formula1.com, "Results", no copy in this repository) and the speed traces of
      13 or 14 best laps at 19 circuits (OpenF1). Lap times and the time lost in four ranges of speed were fitted together through
      what drag, downforce and power are worth in this simulator (`speed_profile`) on 14 circuits; 8 others checked it.
  [R] engines are shared: Mercedes, McLaren, Williams and Aston Martin; Ferrari and Audi (then Sauber); Red Bull and Alpine have their
      own. So `power` is one number per maker, not per team.
  [E] how far a value may be from zero before the data have to insist: 3% drag, 8% and 6% downforce, 1.5% power (priors).
McLaren's car is the corrected car itself: that one was fitted to the pole laps, and McLaren was on average 0.06% from the best.
Standard errors are about 2 points of drag, 3 of downforce and 1 of power: the time that a car loses is known much better than what
part of the car loses it. Which driver a team had cannot be told from its car: the car carries what the faster of the two did.
Audi stands for the Sauber of 2025. The second Red Bull is that car's average driver of 2025, not today's.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LOW_MPS, HIGH_MPS = 120 / 3.6, 230 / 3.6    # below the first the low-speed value holds, above the second the high-speed one [E]


@dataclass(frozen=True)
class TeamCar:
    """Changes against the corrected car in percent; `wear` too. `drivers`: % of a lap that each of the two is slower than the car's best."""
    drag: float = 0.0
    low: float = 0.0       # downforce below LOW_MPS
    high: float = 0.0      # ...and above HIGH_MPS
    power: float = 0.0
    wear: float = 0.0
    drivers: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        values = (self.drag, self.low, self.high, self.power, self.wear)
        if not all(np.isfinite(v) and abs(v) <= 20 for v in values):
            raise ValueError("teams differ by a few percent: values must lie between -20 and 20")
        if len(self.drivers) != 2 or not all(0 <= d <= 2 for d in self.drivers):
            raise ValueError("two drivers, each 0 to 2 percent of a lap slower than the car's best")

    def downforce(self, v) -> np.ndarray:
        """Share of the corrected car's downforce at these speeds (m/s)."""
        high = np.clip((np.asarray(v, dtype=float) - LOW_MPS) / (HIGH_MPS - LOW_MPS), 0.0, 1.0)
        return 1 + (self.low + (self.high - self.low) * high) / 100


SAME = TeamCar()
# [M] [F] as above. `wear` [M]: how much faster laps got slower with the age of the tyres, 13 dry races of 2025; no team is further from
# the others than twice its standard error (0.003 to 0.005% of a lap per lap of age, of 0.046), so 0.3 of each difference is kept
TEAM_CARS: dict[str, TeamCar] = {
    "Red Bull": TeamCar(-0.6, -4.6, -2.1, 0.7, 1, (0.0, 0.65)),
    "Mercedes": TeamCar(-1.1, -0.8, -5.8, 0.0, -3, (0.0, 0.21)),
    "McLaren": TeamCar(0.0, 0.0, 0.0, 0.0, -2, (0.0, 0.07)),
    "Ferrari": TeamCar(-0.7, -6.1, -4.7, 0.8, 3, (0.0, 0.14)),
    "Audi": TeamCar(1.4, -8.9, -4.2, 0.8, 0, (0.15, 0.0)),
    "Williams": TeamCar(-0.7, -7.3, -5.2, 0.0, -4, (0.0, 0.02)),
    "Aston Martin": TeamCar(1.1, -5.1, -5.1, 0.0, 2, (0.0, 0.20)),
    "Alpine": TeamCar(0.0, -6.6, -6.8, 0.1, 6, (0.0, 0.23)),
}
