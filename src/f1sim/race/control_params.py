"""What race control decides with: its states and the numbers behind them. See control.py for the rules they come from."""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from .grid import CAR_LENGTH_M

GREEN, VSC, VSC_ENDING, SAFETY_CAR, SC_ENDING, RESTART = range(6)
NOTHING, VIRTUAL, FULL = range(3)  # what an incident brings out
QUEUE_M = 10 * CAR_LENGTH_M        # [R] B5.13.2b


@dataclass(frozen=True)
class ControlParams:
    """All [E] except vsc_ending_s [R]. Shares are of the speed of the ideal lap."""
    sectors: int = 20
    yellow_share: float = 0.9
    double_share: float = 0.6
    vsc_share: float = 0.7         # a lap about 40% longer; also until a car has crossed the safety car line twice
    catch_share: float = 0.85      # after that, until the car has joined the queue
    sc_share: float = 0.62         # the safety car with the leader behind it...
    sc_wait_share: float = 0.35    # ...and before
    slow_mps: float = 5.0          # slower than this a car is in trouble...
    slow_s: float = 1.0            # ...after this long
    wide_m: float = 3.0            # so is a car with its middle this far outside the white line
    near_m: float = 4.0            # a wreck up to here is "on or near the track": safety car
    vsc_within_m: float = 20.0     # up to here virtual safety car, further away only a yellow flag
    react_s: float = 3.0           # from a stopped car to the decision
    recover_sc_s: float = 90.0     # marshals at work
    recover_vsc_s: float = 45.0
    warn_m: float = 150.0          # an incident this soon after a sector starts is also flagged in the one before
    vsc_ending_s: float = 12.0
    longest_wait_s: float = 200.0  # for stragglers to join the queue
    least_led_laps: float = 1.5    # that the leader follows the safety car before it is told to go in
    blue_s: float = 1.2
    neutralise: bool = True        # False: yellow flags only, never a virtual or full safety car

    def __post_init__(self):
        values = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "neutralise"}
        if not all(np.isfinite(v) and v > 0 for v in values.values()) or self.sectors != int(self.sectors):
            raise ValueError("all values must be above zero, and the sectors a whole number")
        if any(v > 1 for name, v in values.items() if name.endswith("share")):
            raise ValueError("shares of the ideal speed cannot be above 1")
        if not 10 <= self.vsc_ending_s <= 15:
            raise ValueError("vsc_ending_s must be 10 to 15 s")
        if not self.sc_wait_share <= self.sc_share < self.vsc_share or self.near_m > self.vsc_within_m:
            raise ValueError("the safety car must be slower than the cars, and near_m not above vsc_within_m")
