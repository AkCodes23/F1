"""Steering and pedals of the driver of the corrected car: he knows what his tyres need, and corrects only the rest.

ExpertDriver decides which curvature and which acceleration it wants; this turns them into steering and pedal.
The older cars' driver steers by the slip it feels: each step adds what the car lacked in turning, which runs away once
the tyres are near their limit, and swings when the rear is (Spielberg, s 2700). Here the wheel sets the slip of the front
tyres, and with it their force, as in Kapania and Gerdes 2015 (https://doi.org/10.1080/00423114.2015.1055279) [P]: as much as
holds the rear's force in balance, and what is needed to bring yaw rate and rear slip to those that belong to the curvature.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from f1sim.car.dynamic import AIR_DENSITY, COMBINED_CAP, GRAVITY

from .dynamics import COND, FORCE, pacejka
from .limit_plan import HOLDS_AT, limits_of



@dataclass(frozen=True)
class HandParams:
    preview_s: float = 0.10       # how far ahead the line's bend is read [F]
    path_gain: float = 2.5        # 1/s: how fast the car returns to its path [F]
    path_damping: float = 1.0
    most_return: float = 0.3      # share of the grip that may be spent on returning [F]
    turn_gain: float = 14.0       # 1/s: how firmly the yaw rate is brought to that of the curvature [F]
    slide_gain: float = 3.0       # 1/s: the same for the slip of the rear [F]
    ease_from: float = np.radians(6.5)    # rear slip from which the throttle is eased [F]
    ease_to: float = np.radians(11.0)     # ...and at which it is shut [F]
    more_from: float = np.radians(2.0)    # the same for slip beyond what the bend needs: the rear is stepping out [E]
    more_to: float = np.radians(5.0)      # [E]
    most_used: float = 0.997      # share of an axle's grip that is asked for at most
    speed_gain: float = 3.0       # m/s^2 per m/s of speed error
    brake_kept: float = 0.25      # share of the brakes still used at the cornering limit


PARAMS = HandParams()


class SharpHands:
    def __init__(self, sim, params: HandParams = PARAMS):
        self.sim, self.params, self._limits = sim, params, limits_of(in_this_air(sim))
        self.front_most = 1.0   # share of the front tyres' grip for which the wheel is turned at most; race/drivers.py lowers it per car

    def _look(self, row: int, v) -> np.ndarray:
        return np.interp(v, np.arange(self._limits.table.shape[1]), self._limits.table[row])

    def _pressed(self, v, bend) -> np.ndarray:
        """Load on the tyres against that on a flat road, from dips, crests and banking."""
        sim, at = self.sim, (self.sim.track_id, self.sim.near)
        lift = self._limits.lift * v**2
        up = v**2 * (sim._crest[at] - bend * np.sin(sim._bank[at]))
        return np.maximum(GRAVITY * np.cos(sim._bank[at]) + up + lift, 0.1 * GRAVITY) / (GRAVITY + lift)

    def look(self, v, bend, trust) -> None:
        """Once per step, before the others: how hard the axles have to work for this curvature."""
        sim, car, f = self.sim, self.sim.car, self.sim.force
        self._grip = trust * self._pressed(v, bend)
        self._across = v**2 * bend + GRAVITY * np.sin(sim._bank[sim.track_id, sim.near])
        self._held = self._left_by_the_wake()
        self._share = self._across / (self._look(0, v) * self._grip * self._held[0])
        braking = np.maximum(-sim.last_pedal, 0.0) * car.brake_force / sim.mass / car.rotating
        driving = np.maximum(sim.last_pedal, 0.0) * car.power / v / sim.mass / car.rotating
        braked = COMBINED_CAP * np.minimum(braking / (self._look(2, v) * self._grip * self._held.min(axis=0)), 1.0)
        driven = COMBINED_CAP * np.minimum(driving / (self._look(1, v) * self._grip), 1.0)
        ahead, behind = car.cg_to_front / car.wheelbase, 1 - car.cg_to_front / car.wheelbase
        moved = f[:, FORCE["ax"]] * car.cg_height / car.wheelbase * sim.mass   # N of load that braking brings forward
        self._front = self._look(0, v) * behind / self._look(6, v) * self._grip * np.sqrt(1 - braked**2) * _loaded(-moved, f[:, FORCE["load_front"]])
        self._rear = self._look(0, v) * ahead / self._look(5, v) * self._grip * np.sqrt(1 - np.maximum(braked, driven)**2) * _loaded(moved, f[:, FORCE["load_rear"]])

    def _left_by_the_wake(self) -> np.ndarray:
        """(front, rear): share of each axle's load, and so of its grip, that the air of a car ahead leaves. Exactly 1 in clean air."""
        sim, car = self.sim, self.sim.car
        press = self._limits.lift * car.mass * sim.v**2   # N of downforce in this air
        load = np.maximum(sim.force[:, [FORCE["load_front"], FORCE["load_rear"]]].T, 1.0)
        lost = press * np.array([car.aero_front * (1 - sim.cond[:, COND["lift_front"]]), (1 - car.aero_front) * (1 - sim.cond[:, COND["lift_rear"]])])
        return load / (load + np.maximum(lost, 0.0))

    def returning(self, v, off, wrong) -> np.ndarray:
        """Curvature to add for a car `off` m to the left of its path that moves away from it at the angle `wrong` (rad)."""
        p = self.params
        most = p.most_return * self._look(0, v)
        push = -p.path_gain**2 * off - 2 * p.path_damping * p.path_gain * v * np.sin(wrong)
        return np.clip(push, -most, most) / v**2

    def _slip(self, used) -> np.ndarray:
        """rad at which an axle gives this share of its grip."""
        return np.sign(used) * np.interp(np.minimum(np.abs(used), self.params.most_used), HOLDS_AT, self._limits.slip)

    def steer(self, v, bend) -> np.ndarray:
        """All + to the left. A tyre pushes against its slip."""
        sim, car, p = self.sim, self.sim.car, self.params
        ahead, behind = car.cg_to_front, car.wheelbase - car.cg_to_front
        slip = np.arctan2(sim.vy - behind * sim.yaw_rate, v)
        rear = -pacejka(slip, car.tyre_b, car.tyre_c, car.tyre_e) * self._rear
        wanted = -self._slip(self._across * ahead / car.wheelbase / self._rear)
        self._more = np.abs(slip) - np.abs(wanted)
        turn = p.turn_gain * (v * bend - sim.yaw_rate) - p.slide_gain * (wanted - slip) * v / behind
        front = (turn * car.yaw_inertia / sim.mass + behind * rear) / ahead
        moving = np.arctan2(sim.vy + ahead * (sim.yaw_rate + 0.5 * sim.dt * turn), v)
        return moving + self._slip(np.clip(front / self._front, -self.front_most, self.front_most))

    def pedal(self, v, want, slope, trust, throttle, brakes) -> np.ndarray:
        """`want`: m/s^2 along the road. `throttle` and `brakes`: shares of traction and of brake torque to count on."""
        sim, car, p = self.sim, self.sim.car, self.params
        front, rear = np.abs(sim.force[:, FORCE["slip_front"]]), np.abs(sim.force[:, FORCE["slip_rear"]])
        weight = car.cg_to_front / car.wheelbase
        scrub = np.abs(sim.force[:, FORCE["ay"]]) * ((1 - weight) * front + weight * rear)
        mass = sim.mass * car.rotating
        force = (want + GRAVITY * np.sin(slope) + self._look(3, v) + scrub) * mass
        held = np.clip(np.minimum((p.ease_to - rear) / (p.ease_to - p.ease_from),
                                  (p.more_to - self._more) / (p.more_to - p.more_from)), 0.0, 1.0)
        busy = np.minimum(np.abs(self._share) * self._look(5, v), 1.0)
        most = self._look(1, v) * self._grip * self._held[1] * np.sqrt(1 - busy**2) * held * throttle * mass
        push = np.minimum(force, most) * v / car.power
        spare = np.sqrt(1 - np.minimum(np.abs(self._share), 1.0) ** 2)
        hardest = self._look(2, v) * self._grip * self._held.min(axis=0) * np.maximum(spare, p.brake_kept) * mass
        return np.where(force >= 0, push, np.maximum(force, -hardest) / (car.brake_force * brakes))


def in_this_air(sim, step: float = 0.0):
    """The car with the drag and downforce that it has in the air of the weather simulated now, thin in Mexico City.
    `step`: round the density to steps of this share, for what takes minutes to work out again, such as a racing line."""
    from .weather import Sky
    sky = next((e for e in getattr(sim, "effects", ()) if isinstance(e, Sky)), None)
    ratio = 1.0 if sky is None or not sim.car.dynamic else sky.weather.density / AIR_DENSITY
    if step:
        ratio = round(ratio / step) * step
    if abs(ratio - 1.0) <= 1e-4:
        return sim.car
    return replace(sim.car, drag_area=sim.car.drag_area * ratio, lift_area=sim.car.lift_area * ratio)


HEAVY_JUDGED_AT = 60.0     # m/s: the speed for which a driver judges a car heavy with fuel
LOOSE_REAR = 1.0           # a rear with less grip than the front counts this much lower again: the car turns unstable there [E]
WEAKEST_BRAKES = 0.3       # share of the braking torque below which the foot no longer presses harder [E]


def heavy(sim) -> np.ndarray:
    """Cornering grip left with the fuel on board: weight loads the tyres as much as it has to be turned, but the downforce
    has to turn more mass."""
    down = 0.5 * AIR_DENSITY * sim.car.lift_area * HEAVY_JUDGED_AT**2
    return (GRAVITY + down / sim.mass) / (GRAVITY + down / sim.car.mass)


def felt_grip(sim) -> np.ndarray:
    """Share of the usual grip that tyres and fuel leave."""
    out = sim.condition.outputs
    rear = out.grip_rear - LOOSE_REAR * np.maximum(out.grip_front - out.grip_rear, 0.0)
    return np.minimum(np.minimum(out.grip_front, rear) * heavy(sim), 1.0)


def felt_brakes(sim) -> np.ndarray:
    """Share of their torque that the discs give: cold ones bite badly, and a driver presses harder then."""
    out, front = sim.condition.outputs, sim.car.brake_front
    return np.maximum(front * out.brake_front + (1 - front) * out.brake_rear, WEAKEST_BRAKES)


def _loaded(more, load) -> np.ndarray:
    """Grip of an axle whose load of `load` N includes `more` from braking or driving, against that at a steady speed."""
    return np.clip(load / np.maximum(load - more, 1.0), 0.5, 1.5)


__all__ = ["HandParams", "PARAMS", "LOOSE_REAR", "SharpHands", "felt_brakes", "felt_grip", "heavy", "in_this_air"]
