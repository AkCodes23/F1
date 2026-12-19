"""A scripted driver: follows the centreline at a safe speed. The yardstick for the learned ones."""
from __future__ import annotations

import numpy as np

from .batch import BatchSim
from .dynamics import FORCE

AIM_BASE_M, AIM_PER_SPEED = 4.0, 0.18
SPEED_MARGIN = 0.94
PEDAL_GAIN = 0.4
MAX_SLIP = 0.1  # rad
SLIDE = 0.12    # rad of rear slip at which the driver is off both pedals


class CentrelineDriver:
    def __init__(self, sim: BatchSim):
        self.sim = sim

    def act(self) -> np.ndarray:
        sim = self.sim
        actions = np.zeros((sim.n_cars, 2), dtype=np.float32)
        limits = sim.steer_limit()
        for c in range(sim.n_cars):
            v = sim.v[c]
            aim = AIM_BASE_M + AIM_PER_SPEED * v
            tx, ty, _ = sim.tracks[sim.track_id[c]].pose_at(sim.s[c] + aim)
            dx, dy = tx - sim.x[c], ty - sim.y[c]
            angle = np.arctan2(dy, dx) - sim.heading[c]
            extra = 0.0
            if sim.car.dynamic:  # the car travels slightly sideways, and its tyres need slip to turn it
                angle -= np.arctan2(sim.vy[c], max(v, 1.0))
                extra = np.clip(sim.force[c, FORCE["slip_rear"]] - sim.force[c, FORCE["slip_front"]], -MAX_SLIP, MAX_SLIP)
            steer = np.arctan(sim.car.wheelbase * 2 * np.sin(angle) / np.hypot(dx, dy)) + extra
            target = SPEED_MARGIN * sim.safe_speed(c, sim.s[c] + v * sim.dt)
            pedal = PEDAL_GAIN * (target - v)
            if sim.car.dynamic:  # only the grip that cornering leaves over, or the rear steps out
                cornering = min(1.0, abs(v * sim.yaw_rate[c]) / sim.car.grip(v))
                sliding = min(1.0, abs(sim.force[c, FORCE["slip_rear"]]) / SLIDE)  # ease off both pedals in a slide
                spare = np.sqrt(1 - cornering**2) * (1 - sliding**2)
                pedal = np.clip(pedal, -spare, sim.car.traction_pedal(v, spare))
            actions[c] = steer / limits[c], pedal
        return np.clip(actions, -1, 1)
