"""A standing start: five lights, a reaction that differs, and a clutch that grips well or badly.

Race time 0 is when the lights go out; they come on before that. Until a car's driver has reacted it stands. Then the
throttle is held to a share of the traction up to 100 km/h: that share is the quality of the start.

[R] five red lights a second apart (2025 Sporting Regulations 43.11 and 44.10), out again after 0.2 to 3 s (formula1.com, "Why race
    starts are..."); reaction 0.2 to 0.3 s (mclaren.com, "Carlos Sainz, Lando Norris reaction time"); 0 to 100 km/h in 2.9 to 3.3 s, most
    cars 3.1 to 3.2 s (f1technical.net 27403, Budapest 2025); an anti-stall start there cost 1.3 s (Formula Data Analysis)
[E] how much of the spread belongs to the driver and how much to the day, and how often a start fails
Left out: formation lap, false starts (nobody can move early), and the choice of the bite point.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from f1sim.sim.limit_plan import is_sharp

LIGHTS, LIGHT_S = 5, 1.0      # [R]
CLUTCH_MPS = 100 / 3.6        # up to here the start is the clutch's and the tyres'
LONGEST_S = 8.0               # after this long it is over anyway
LAUNCH = 0.95, 0.98            # share of the traction for the older cars, and for the corrected one with its lower friction [F]
ALL_HE_DARES = 0.8            # share of that throttle from which the driver of the corrected car is not lifting for anybody [E]


@dataclass(frozen=True)
class StartParams:
    hold_s: tuple[float, float] = (0.2, 3.0)   # [R]
    reaction_s: float = 0.25                   # mean [R]
    driver_s: float = 0.015                    # spread between drivers [E]
    start_s: float = 0.025                     # ...and from start to start; together most are within 0.2 to 0.3 s
    quickest_s: float = 0.16                   # [E]
    launch: float | None = None                # share of the traction, mean [F] to 3.1 to 3.2 s; None: LAUNCH of the car
    launch_driver: float = 0.01                # [E]
    launch_start: float = 0.025                # [E] with the one above gives the published 2.9 to 3.3 s
    fails: float = 0.05                        # share of starts with wheelspin or a bog-down [E]
    failed_launch: float = 0.45                # share of the traction meanwhile [E]...
    failed_s: tuple[float, float] = (0.5, 1.5) # ...for this long [E]; the longest lose about as much as anti-stall did

    def __post_init__(self):
        if not 0 < self.hold_s[0] <= self.hold_s[1] or not 0 < self.failed_s[0] <= self.failed_s[1]:
            raise ValueError("times must be above zero, the shorter one first")
        if min(self.driver_s, self.start_s, self.launch_driver, self.launch_start) < 0 or not 0 <= self.fails <= 1:
            raise ValueError("spreads cannot be negative, and a share lies between 0 and 1")
        launch = LAUNCH[0] if self.launch is None else self.launch
        if not 0 < self.failed_launch <= 1 or not 0 < launch <= 1 or not 0 < self.quickest_s <= self.reaction_s:
            raise ValueError("launch shares lie above 0 and up to 1, and nobody reacts before the lights")


class Starts:
    """`lights`: how many are on. `reaction`, `launch`, `failed`: of the latest start, per car."""

    def __init__(self, race, params: StartParams = StartParams()):
        self.race, self.params, self.count = race, params, 0
        n, rng = race.sim.n_cars, np.random.default_rng([race.seed, 2])
        self._driver_s = rng.normal(0.0, params.driver_s, n)
        self._driver_launch = rng.normal(0.0, params.launch_driver, n)
        self.out_at = -np.inf
        self._waits = np.zeros(n, dtype=bool)
        if race.t == 0 and not race.sim.v.any() and not race.sim.travelled.any():
            self._draw()
            race.t = -self._lasts  # the clock of the race starts when the lights go out
            race.sim.t[:] = race.t
            self.out_at = 0.0

    def begin(self) -> None:
        """Lights on for a further start, with the cars on the grid."""
        self._draw()
        self.out_at = self.race.t + self._lasts

    def _draw(self) -> None:
        p, n = self.params, self.race.sim.n_cars
        rng = np.random.default_rng([self.race.seed, 3, self.count])
        self.count += 1
        self._lasts = LIGHTS * LIGHT_S + rng.uniform(*p.hold_s)
        self.reaction = np.maximum(p.reaction_s + self._driver_s + rng.normal(0.0, p.start_s, n), p.quickest_s)
        mean = LAUNCH[is_sharp(self.race.sim.car)] if p.launch is None else p.launch
        self.launch = np.clip(mean + self._driver_launch + rng.normal(0.0, p.launch_start, n), p.failed_launch, 1.0)
        self.failed = rng.random(n) < p.fails
        self._failed_s = rng.uniform(*p.failed_s, n)
        self._waits = np.ones(n, dtype=bool)

    @property
    def waiting(self) -> bool:
        return self.race.t < self.out_at

    @property
    def lights(self) -> int:
        since = self.race.t - (self.out_at - self._lasts) if self.waiting else -1.0
        return int(np.clip(np.floor(since / LIGHT_S) + 1, 0, LIGHTS))

    def apply(self, actions: np.ndarray, by_hand: int | None = None) -> np.ndarray:
        """`actions` as the start allows them. `by_hand`: a car that a person drives, who reacts for themselves."""
        since = self.race.t - self.out_at
        if since > LONGEST_S:
            return actions
        sim = self.race.sim
        self._waits &= np.abs(sim.v) < 1.0  # a car that was put somewhere at speed is not at the start
        reaction, share = self.reaction.copy(), np.where(
            self.failed & (since < self.reaction + self._failed_s), self.params.failed_launch, self.launch)
        if by_hand is not None:
            reaction[by_hand], share[by_hand] = 0.0, 1.0
        stands, slow = self._waits & (since < reaction - 1e-9), sim.v < CLUTCH_MPS
        most = np.where(slow & (since >= 0), sim.car.traction_pedal(sim.v, share), 1.0)
        pedal = np.where(stands, -1.0, np.minimum(actions[:, 1], most))
        if is_sharp(sim.car):   # he presses a little less than he may; with a free road the clutch decides, not he
            grip = sim.condition.outputs.grip_rear if sim.wearing else 1.0   # he asks for less on cold tyres, and that is no lifting
            pedal = np.where(slow & ~stands & (since >= 0) & (actions[:, 1] > ALL_HE_DARES * grip * most), most, pedal)
        return np.column_stack([np.where(stands, 0.0, actions[:, 0]), pedal])
