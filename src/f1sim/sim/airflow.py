"""Air that meets the car at an angle, and the travel of the DRS flap: BatchSim(..., effects=[..., Airflow()]).

At an angle, from a slide or from wind, wings and floor work less well. Past `free_yaw_deg` the car loses downforce and
gains drag with the square of the angle's sine. Below that angle nothing changes, because the downforce was fitted to
real laps, whose corners already contain the normal small angle. The size is from a published aero map of a ground
effect F1 car [1]: at 8 degrees 9% of the downforce is gone and the balance is 3.9% further forward, read here as 5.5%
of the front's and 11.8% of the rear's share. Beyond 8 degrees the curve is an extrapolation [E].
Wind from the side (the crosswind of sim/weather.py; put Sky before this) also pushes the car, behind its centre of
mass, so the nose turns into the wind. No open numbers for an F1 car were found: the push is that of a sports car with
a rear wing in a wind tunnel [2] on an F1 car's frontal area, its lever that of a Formula Student car [3], scaled by
the wheelbase [E]. Only the part that the wind adds is applied: the tyres were fitted with the rest in them.
The flap: the compiled step opens and shuts it at once. This effect corrects drag and rear downforce until a real one
would have arrived. It uses the car's standard flap; with another rear wing (sim/garage.py) the few steps of travel are
slightly off, the open and shut ends are exact. Put this effect before Ride, which reads the downforce of each axle.

[1] J. Mayordomo, A. Villar, "Why F1 teams would be lost without aero maps", Racecar Engineering, 5 March 2026 (CFD)
[2] S. Rijns et al., Physics of Fluids 36, 045112 (2024): side force coefficient 0.77 at 20 degrees
[3] D. Balasko, F. Zonta, J. Fluids Eng. 148, 031202 (2025): 62.7 N of side force with 19.5 Nm of yaw
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dynamics import COND, DRS_PEDAL
from .effects import Effect
from .telemetry import Channel
from .weather import Sky

LIFT_FRONT, LIFT_REAR, DRAG = COND["lift_front"], COND["lift_rear"], COND["drag"]
SIDE, YAW = COND["side_push"], COND["yaw_push"]
SLOW = 5.0  # m/s below which the angle means nothing


@dataclass(frozen=True)
class AirflowParams:
    free_yaw_deg: float = 3.0    # angle that the fitted car already contains [E]
    yaw_lift_front: float = 3.3  # front downforce lost per sine squared: 5.5% at 8 degrees [P, 1]
    yaw_lift_rear: float = 7.1   # and at the rear: 11.8% [P, 1]
    yaw_drag: float = 5.0        # drag gained, likewise [E]
    least_lift: float = 0.2      # share of the downforce left when the car is fully sideways [E]
    most_drag: float = 2.0       # times the normal drag at most [E]
    side_area: float = 3.3       # m^2 per radian: 2.2 per radian [2] on 1.5 m^2 of frontal area [E]
    side_lever: float = 0.2      # wheelbases that the push acts behind the centre of mass [3, E]
    most_side_deg: float = 25.0  # angle beyond which the push no longer grows [E]
    flap_open_s: float = 0.15    # s from shut to open [E]
    flap_close_s: float = 0.10   # s from open to shut [E]

    def __post_init__(self):
        limits = {"free_yaw_deg": (0, 30), "yaw_lift_front": (0, 100), "yaw_lift_rear": (0, 100), "yaw_drag": (0, 100), "least_lift": (0, 1),
                  "most_drag": (1, 10), "side_area": (0, 20), "side_lever": (-0.5, 0.5), "most_side_deg": (0, 90), "flap_open_s": (0, 2), "flap_close_s": (0, 2)}
        for name, (low, high) in limits.items():
            if not low <= getattr(self, name) <= high:  # also catches NaN
                raise ValueError(f"{name} must be between {low} and {high}, got {getattr(self, name)}")


def downforce_kept(ahead, across, params: AirflowParams | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(front, rear): share of the downforce left in air that meets the car with these speeds (m/s)."""
    p = params or AirflowParams()
    beyond = _beyond(ahead, across, p)
    return tuple(np.maximum(1 - k * beyond, p.least_lift) for k in (p.yaw_lift_front, p.yaw_lift_rear))


def _beyond(ahead, across, p: AirflowParams) -> np.ndarray:
    """Sine squared of the air's angle, less what the fitted car already contains."""
    speed_sq = ahead**2 + across**2
    sideways = np.where(speed_sq > SLOW**2, across**2 / np.maximum(speed_sq, SLOW**2), 0.0)
    return np.maximum(sideways - np.sin(np.radians(p.free_yaw_deg)) ** 2, 0.0)


class Airflow(Effect):
    def __init__(self, params: AirflowParams = AirflowParams()):
        self.params = params

    def bind(self, sim) -> None:
        self.flap = np.zeros(sim.n_cars)      # 0 shut .. 1 open
        self.kept = np.ones(sim.n_cars)       # share of the downforce left by the angle, both axles together
        self.angle = np.zeros(sim.n_cars)     # rad between the nose and the air that meets it, + coming from the right
        self.push = np.zeros(sim.n_cars)      # N to the left that the wind adds
        self._sky = next((e for e in sim.effects if isinstance(e, Sky)), None)

    def renew(self, sim, c: int) -> None:
        self.flap[c], self.kept[c], self.angle[c], self.push[c] = 0.0, 1.0, 0.0, 0.0

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        p = self.params
        ahead, across = sim.v, -sim.vy
        if self._sky is not None and (self._sky.weather.wind or self._sky.weather.gusts):
            ahead, across = sim.v + self._sky.headwind, self._sky.crosswind - sim.vy
            self._blow(sim, cond, ahead, across)
        self.angle = np.where(np.hypot(ahead, across) > SLOW, np.arctan2(across, np.maximum(ahead, 1e-3)), 0.0)
        front, rear = downforce_kept(ahead, across, p)
        share = sim.car.aero_front
        self.kept = share * front + (1 - share) * rear
        cond[:, LIFT_FRONT] *= front
        cond[:, LIFT_REAR] *= rear
        cond[:, DRAG] *= np.minimum(1 + p.yaw_drag * _beyond(ahead, across, p), p.most_drag)
        self._move_flap(sim, cond, actions)

    def _blow(self, sim, cond: np.ndarray, ahead: np.ndarray, across: np.ndarray) -> None:
        """The push of the air as it blows, less that of still air at the same speed."""
        p, most = self.params, np.radians(self.params.most_side_deg)
        force = lambda along, side: (along**2 + side**2) * np.clip(np.arctan2(side, np.maximum(along, 1e-3)), -most, most)
        pressed = 0.5 * self._sky.weather.density * p.side_area
        moving = np.clip((sim.v - SLOW) / SLOW, 0.0, 1.0)  # a standing car is held by its tyres
        self.push = moving * pressed * (force(ahead, across) - force(sim.v, -sim.vy))
        cond[:, SIDE] += self.push
        cond[:, YAW] -= self.push * p.side_lever * sim.car.wheelbase

    def _move_flap(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        """The compiled step is about to use `wanted`; give it the mean place of the real flap instead."""
        p, car = self.params, sim.car
        wanted = (sim.drs_allowed & sim._drs[sim.track_id, sim.near] & (actions[:, 1] > DRS_PEDAL)).astype(float)
        up, down = (sim.dt / max(s, sim.dt) for s in (p.flap_open_s, p.flap_close_s))
        moved = np.clip(wanted, self.flap - down, self.flap + up)
        mean, self.flap = 0.5 * (self.flap + moved), moved
        for column, open_factor in ((DRAG, car.drs_drag), (LIFT_REAR, car.drs_rear_lift)):
            cond[:, column] *= (1 - (1 - open_factor) * mean) / np.where(wanted > 0, open_factor, 1.0)

    def channels(self) -> tuple[Channel, ...]:
        return (
            Channel("flap_position", "aero", "%", "how far the DRS flap has opened", lambda step: 100 * self.flap),
            Channel("yaw_downforce", "aero", "%", "downforce left by the angle the car moves at", lambda step: 100 * self.kept),
            Channel("air_angle", "aero", "deg", "between the nose and the air that meets it, + coming from the right",
                    lambda step: np.degrees(self.angle)),
            Channel("side_force", "aero", "kN", "push of the wind, + to the left", lambda step: self.push / 1e3),
        )
