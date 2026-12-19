"""What a team may change on the car between circuits: wings, brake bias and the final drive (dynamic car only).

`tuned(car, setup)` is the same car with that set-up, so everything worked out from a car (grip tables, the expert's
braking points, ideal laps) fits it. For cars with different set-ups in one simulation see sim/garage.py.

Wing levels run from -1 (Monza) over 0 (the car as it was fitted to real laps) to 1 (Monaco). Teams publish neither
downforce nor drag, so the shares below are estimates [E]; `python -m f1sim.validate_setup` shows what they do to laps.
The front wing is taken to press on the front axle only and the rear wing on the rear axle only [E].

Since 2014 the rules have fixed the gear ratios for a whole season [R], so `final_drive` is a choice for a season,
not for a circuit, and one simulation has one value for all its cars.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from .dynamic import DynamicCar

FRONT_LIFT, REAR_LIFT = 0.25, 0.28   # share of the whole car's downforce made by each wing at level 0 [E]
FRONT_DRAG, REAR_DRAG = 0.10, 0.30   # share of the drag [E]
# Change of a wing's own downforce and drag over one level [E]. The drag is chosen so that little wing wins at Monza:
# with 0.40 the standard wing was fastest there. So that Monza result is put in, not a finding.
LIFT_PER_LEVEL, DRAG_PER_LEVEL = 0.35, 0.60
BIAS_RANGE = (0.50, 0.65)            # [E], usual is 0.55-0.60
DRIVE_RANGE = (0.90, 1.10)           # [E]


@dataclass(frozen=True)
class Setup:
    front_wing: float = 0.0     # -1 least, 1 most downforce
    rear_wing: float = 0.0
    brake_bias: float = DynamicCar.brake_front  # share of braking on the front axle
    final_drive: float = 1.0    # above 1: shorter gears, more revs at the same speed

    def __post_init__(self):
        for name, low, high in (("front_wing", -1, 1), ("rear_wing", -1, 1), ("brake_bias", *BIAS_RANGE),
                                ("final_drive", *DRIVE_RANGE)):
            if not low <= getattr(self, name) <= high:  # also catches NaN
                raise ValueError(f"{name} must be between {low} and {high}, got {getattr(self, name)}")

    def sheet(self) -> dict[str, float]:
        """For Weekend.set_up, whose parc ferme compares set-ups by name."""
        return asdict(self)


def tuned(car: DynamicCar, setup: Setup) -> DynamicCar:
    """`car` with `setup`. The standard set-up returns the very same car."""
    if setup == Setup(brake_bias=car.brake_front):
        return car
    more_front = FRONT_LIFT * LIFT_PER_LEVEL * setup.front_wing
    more_rear = REAR_LIFT * LIFT_PER_LEVEL * setup.rear_wing
    front, rear = car.aero_front + more_front, 1 - car.aero_front + more_rear
    lift = front + rear
    wing = DRAG_PER_LEVEL * setup.rear_wing  # change of the rear wing, which the flap belongs to
    drag = 1 + FRONT_DRAG * DRAG_PER_LEVEL * setup.front_wing + REAR_DRAG * wing
    # The open flap takes away a share of the rear wing, so a small wing gains less from it.
    flap_drag = (1 - car.drs_drag) * (1 + wing)
    flap_lift = (1 - car.drs_rear_lift) * (1 - car.aero_front) * (1 + LIFT_PER_LEVEL * setup.rear_wing)
    return replace(car, lift_area=car.lift_area * lift, aero_front=front / lift, drag_area=car.drag_area * drag,
                   drs_drag=1 - flap_drag / drag, drs_rear_lift=1 - flap_lift / rear, brake_front=setup.brake_bias,
                   gear_m_per_rev=tuple(g / setup.final_drive for g in car.gear_m_per_rev))
