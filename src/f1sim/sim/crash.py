"""What a hit breaks: Damage(crash=CrashParams()). For the corrected car; without it damage.py keeps its older, simpler rule.

A hit is judged by `crush`, the speed at which this car alone against a rigid wall would have as much energy to crush [P]. Two cars
share what their contact takes out of them, so 6 m/s nose to tail is 3 m/s for each, and 6 m/s square into a barrier is 4.6 m/s,
as the barrier gives way and takes some of it [E].
What breaks grows with that energy, so with the square of the speed [P], from a speed that leaves no mark. What it costs grows with the
square of the broken share, see Damage.felt. Which part breaks follows from where the car was touched, see `parts_hit`:
  * front end: the front wing. If it was hit at one side, what the wing does not absorb goes into the wheel behind it;
  * a wheel, which is what two cars side by side touch with: its suspension, and the tyre may be cut;
  * between the wheels: floor and sidepod;
  * rear end: diffuser and rear wing, at one side the tyre too: the wing of the car behind cuts it.
A car stops with a broken suspension or all of floor and rear wing gone. Above `wreck` it is out at once.

[R] what teams said about cars that raced on with broken parts: 0.1 s a lap for floor and endplate (Mercedes, Mexico), 0.4 (Mercedes,
Jeddah 2021), 0.6 with half a wing loose (Mercedes, Imola 2021). Of 230 cars in collisions that the stewards noted in 70 races of 2023 to 2025
71% drove on, 13% stopped within a lap or so (10% do so anyway) and 16% were out within two laps (counted from OpenF1).
The crash structure at the front is approved at about 15 m/s against a wall.
[P] physics, [E] estimate: nobody publishes at which speed a part breaks, so every speed below is one.
Left out: debris, damage that gets worse by itself, and which kind of barrier stands where.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

NOSE, FLOOR = 0, 1                 # columns of the parts; the four wheels FL, FR, RL, RR follow
PARTS = 6
ACROSS = 0.7                       # `along` below this: pushed sideways, more than 45 degrees off the car's own axis [P]
WHEEL_M = 0.5                      # m from the axle up to which a push from the side meets the wheel: its radius of 0.36 and some [E]
ALONGSIDE_M = 0.6                  # m: touched so near the middle, the cars are level and both wheels of the side touch [P]
OUTER = 0.3                        # share of the half width outside which an end is hit at one side: there are the wheels [E]
SOFT = 0.5                         # share of the crush that a wheel feels through the other car's wing [E]


@dataclass(frozen=True)
class CrashParams:
    """m/s of crush: where damage starts, and where all is broken."""
    nose_from: float = 1.0
    nose_full: float = 6.0
    floor_from: float = 1.5
    floor_full: float = 9.0
    wheel_from: float = 2.5
    wheel_full: float = 8.0
    wreck: float = 12.0
    barrier_takes: float = 0.4     # share of the energy that tyres, foam blocks or rails of a barrier absorb. Concrete takes less
    wing_takes: float = 3.0        # crush that the wing in front of a wheel absorbs before the wheel is hit
    cut_from: float = 2.5          # from here a tyre may be cut
    cut: float = 0.025             # risk per m/s above that
    nose_urgent: float = 0.4       # share of the wing gone from which the car comes in for a new one at once, if that still pays
    nose_lap_s: float = 13.0       # s a lap lost with the whole wing gone, times the square of the share gone. Good up to about 0.4:
                                   # 0.2 s at 0.15, 0.7 at 0.25 and 1.9 to 2.4 at 0.4, driven alone in Monza and Suzuka [M]

    def __post_init__(self) -> None:
        for f in fields(self):
            if not 0 <= getattr(self, f.name) < np.inf:  # also catches NaN
                raise ValueError(f"{f.name} must be a number of at least zero")
        if self.barrier_takes >= 1:
            raise ValueError("barrier_takes must be below 1")
        for part in ("nose", "floor", "wheel"):
            if getattr(self, f"{part}_full") <= getattr(self, f"{part}_from"):
                raise ValueError(f"{part}_full must be above {part}_from")

    def broken(self, crush: np.ndarray) -> np.ndarray:
        """Share of each part, (..., PARTS), that hits of this crush break."""
        first = np.array([self.nose_from, self.floor_from] + 4 * [self.wheel_from])
        last = np.array([self.nose_full, self.floor_full] + 4 * [self.wheel_full])
        return np.clip((crush**2 - first**2) / (last**2 - first**2), 0.0, 1.0)

    def pays(self, nose: float, laps: int, stop_s: float) -> bool:
        """Whether a stop of `stop_s` for a new wing alone costs less than going on with this one."""
        return self.nose_lap_s * nose**2 * laps > stop_s

    def risk(self, crush: np.ndarray) -> np.ndarray:
        """Risk for a tyre that met this crush."""
        return self.cut * np.maximum(np.minimum(crush, self.wreck) - self.cut_from, 0.0)


def parts_hit(p: CrashParams, crush: float, ahead: float, left: float, along: float, wall: bool, front_axle: float, rear_axle: float,
              half_width: float) -> tuple[np.ndarray, np.ndarray]:
    """Crush that reaches each part (PARTS) and each tyre (4) of one car. `ahead`, `left`: m from its middle to where it was hit;
    `along`: 1 pushed along its length, 0 sideways; `wall`: it met a barrier, not a car. The axles: m ahead of the middle."""
    parts, tyres = np.zeros(PARTS), np.zeros(4)
    side = 0 if left >= 0 else 1
    front = ahead >= 0
    end, wheel = NOSE if front else FLOOR, side if front else 2 + side
    if along >= ACROSS:
        parts[end] = crush
        if abs(left) > OUTER * half_width:
            parts[2 + wheel] = np.sqrt(max(crush**2 - p.wing_takes**2, 0.0))
            tyres[wheel] = parts[2 + wheel] if front else crush
        return parts, tyres
    beyond = ahead - front_axle if front else rear_axle - ahead    # m that it was hit further out than the axle
    if wall and beyond > -WHEEL_M:      # tyres are as wide as the wings, so a barrier meets both
        parts[2 + wheel] = tyres[wheel] = crush
        parts[end] = SOFT * crush
    elif beyond > WHEEL_M:              # overhang against the wheel of the other car
        parts[end] = crush
        if not front:                   # its wing against this car's rear tyre
            tyres[wheel], parts[2 + wheel] = crush, SOFT * crush
    elif abs(ahead) < ALONGSIDE_M:
        for w in (side, 2 + side):      # half of the energy each
            parts[2 + w] = tyres[w] = crush / np.sqrt(2)
    elif abs(beyond) <= WHEEL_M:
        parts[2 + wheel] = tyres[wheel] = crush
    else:
        parts[FLOOR] = crush
    return parts, tyres
