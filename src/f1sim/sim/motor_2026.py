"""The electric half of the 2026 car: BatchSim(..., "f1-2026", wearing=True, effects=[EngineMap(...), Motor2026(), ...]).

  * the motor gives 350 kW, less the faster the car, and at 345 km/h nothing; with `override[c]` it lasts to 355 (car/rules_2026.py);
  * the store holds 4 MJ, which 12 s would empty. So a plan says where on the lap a joule saves most time (energy_plan.py), and
    a car spends what a lap gives back;
  * the store fills under braking and, up to the 7 MJ of the rules, in bends: there the engine makes more than the tyres can take and
    turns the motor with the rest, for the price of its fuel [P];
  * if that is not enough, where help is worth least, at the ends of the straights, the engine recharges the store at
    full throttle for a few seconds, unless the car has more in store than its driver wants to keep;
  * the wings open wherever a straight lasts over 3 s, for every car.
How much of the store to keep, and when to attack with `override`, is the driver's choice (race/battery.py). The effect takes the place of PowerUnit's ERS modes,
whose plans assume 120 kW: leave PowerUnit in "auto".
"""
from __future__ import annotations

import numpy as np

from f1sim.car.params import speed_profile
from f1sim.car.rules_2026 import CLIP_S, ELECTRIC_W, Car2026, electric_limit, straight_zones

from .dynamics import COND
from .effects import Effect
from .energy_plan import BRAKING, CORNERING, Budget
from .telemetry import Channel

FULL = 0.98            # pedal above which the throttle counts as fully open
SPARE = 0.5            # share of the motor's power that a bend taken at part throttle gives back, for the plan only [E]
LIGHT_PRESS = 0.05     # share of the pedal: the least that counts as braking
SETTLES = 6            # rounds until speed and plan fit each other


def plan_lap(track, car: Car2026, speed: np.ndarray, p) -> tuple[np.ndarray, np.ndarray, float]:
    """(J spent once every better place has been used, where to recharge at full throttle, J that a lap gives back) at `speed`."""
    s, after = track.s, np.roll(speed, -1)
    ds = np.append(np.diff(s), track.length - s[-1])
    seconds = 2 * ds / (speed + after)
    braking = (after**2 - speed**2) / (2 * ds) < BRAKING
    flat_out = ~braking & (speed**2 * np.abs(track.curvature) < CORNERING * car.grip(speed))
    flat_out &= car.traction_pedal(speed, 1.0) >= 1
    starts = np.append(s[braking], s[braking][0] + track.length)
    ahead = starts[np.searchsorted(starts, s)] - s
    value = np.where(flat_out, ahead / speed**3, np.inf)
    full_w = p.mguk_efficiency * ELECTRIC_W
    income = full_w * (seconds[braking].sum() + SPARE * seconds[~braking & ~flat_out].sum())
    worst = np.argsort(value)
    clip = np.zeros(len(s), dtype=bool)
    clip[worst] = (np.cumsum(seconds[worst]) <= min(CLIP_S, max(p.harvest_limit - income, 0.0) / full_w)) & flat_out[worst]
    income = min(p.harvest_limit, income + full_w * seconds[clip].sum())
    good = flat_out & ~clip
    best = np.argsort(np.where(good, -value, np.inf))
    cost = np.empty(len(s))
    cost[best] = np.cumsum(seconds[best] * electric_limit(speed[best])) / p.mguk_efficiency
    return np.where(good, cost, np.inf), clip, income


def ideal_lap(line, car: Car2026, p, zones: np.ndarray, hills=None, start_j: float = 0.0):
    """(speed, seconds, motor share, plan) of the fastest lap that spends what it gets back and `start_j` J besides: 0 lap after
    lap, the full store on a single qualifying lap. The plan is best for one joule more, not proven best for all."""
    speed = speed_profile(line, car, zones, hills)[0]
    for _ in range(SETTLES):
        plan = plan_lap(line, car, speed, p)
        cost, clip, income = plan
        motor = np.where(clip, -1.0, (cost <= income + start_j).astype(float))
        faster, _, seconds = speed_profile(line, car, zones, hills, motor)
        speed = 0.5 * (speed + faster)
    return faster, seconds, motor, plan


class Motor2026(Effect):
    def bind(self, sim) -> None:
        if not isinstance(sim.car, Car2026) or not sim.wearing:
            raise ValueError("Motor2026 needs the car \"f1-2026\" and wearing=True")
        n, p = sim.n_cars, sim.condition.car_params[0]
        self.override = np.zeros(n, dtype=bool)     # set by the caller: within a second of the car ahead
        self._cost, self._clip = np.full(sim._drs.shape, np.inf), np.zeros(sim._drs.shape, dtype=bool)
        income = np.zeros(len(sim.tracks))
        for i, track in enumerate(sim.tracks):
            speed = speed_profile(track, sim.car)[0]
            zones = straight_zones(track, sim.car, speed)
            cost, clip, income[i] = ideal_lap(track, sim.car, p, zones)[3]
            sim._drs[i], sim._drs[i, : len(zones)] = False, zones
            self._cost[i, : len(cost)], self._clip[i, : len(clip)] = cost, clip
        self._income = income[sim.track_id]
        self.budget = Budget(self._income, np.full(n, p.store_capacity), np.full(n, p.deploy_limit))
        self.motor_w, self.clip_w, self.spare_w = np.zeros((3, n))    # W: drives, taken at full throttle, taken in bends

    def renew(self, sim, c: int) -> None:
        self.budget.renew(c, sim.condition.state.charge[c])
        self.motor_w[c] = self.clip_w[c] = self.spare_w[c] = 0.0

    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None:
        state, at = sim.condition.state, (sim.track_id, sim.near)
        self.budget.update(sim.laps, state.deployed, state.charge)
        planned = (self._cost[at] <= self.budget.joules) | self.override
        share = np.where(planned, electric_limit(sim.v, self.override) / ELECTRIC_W, 0.0)
        sim.wearing.limit_deployment(cond, share)
        self.motor_w = np.clip(2 * actions[:, 1] - 1, 0, 1) * share * sim.condition.outputs.ers_available
        p = sim.condition.car_params[0]
        room = np.minimum(p.store_capacity - state.charge, p.harvest_limit - state.harvested)
        short = self.budget.joules <= self._income        # a car with charge to spare does not brake itself to win more
        asks = self._clip[at] & short & ~self.override & (actions[:, 1] >= FULL)
        most = ELECTRIC_W * np.clip(room / p.ers_taper, 0, 1)
        self.clip_w = sim.wearing.divert(cond, np.where(asks, most, 0.0))
        part = (actions[:, 1] > 0) & (actions[:, 1] < FULL) & (share == 0)      # the wheels get what they asked for
        self.spare_w = np.where(part, np.minimum(most, p.engine_power * (1 - actions[:, 1])), 0.0)
        cond[:, COND["lift_front"]] *= np.where(sim.drs, sim.car.straight_front_lift, 1.0)

    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None:
        p, state = sim.condition.car_params[0], sim.condition.state
        stored = (self.clip_w + self.spare_w) * active * p.mguk_efficiency * sim.dt
        burnt = self.spare_w * active / p.engine_power * p.max_fuel_flow / 3600 * sim.dt
        state.fuel[:] = np.maximum(state.fuel - burnt, 0.0)
        state.charge[:] += stored
        state.harvested[:] += stored
        self._ease_cold_discs(sim, actions)

    def _ease_cold_discs(self, sim, actions: np.ndarray) -> None:
        """The motor does most of the rear braking, which leaves the rear discs too cold to bite. What it brakes needs no bite:
        only the rest of the rear braking follows the discs, here and as the driver feels it for the next step [P]."""
        p, state, out = sim.condition.car_params[0], sim.condition.state, sim.condition.outputs
        demand = np.maximum(-actions[:, 1], LIGHT_PRESS) * sim.car.brake_force * (1 - sim.car.brake_front)
        room = np.clip(np.minimum(p.store_capacity - state.charge, p.harvest_limit - state.harvested) / p.ers_taper, 0, 1)
        motor = np.minimum(ELECTRIC_W * room / np.maximum(sim.v, 1.0) / demand, 1.0)
        out.brake_rear[:] = motor + (1 - motor) * out.brake_rear

    def channels(self) -> tuple[Channel, ...]:
        return (Channel("motor_2026", "ERS", "kW", "electric power at the motor, below zero while the engine recharges the store",
                        lambda p: (self.motor_w - self.clip_w - self.spare_w) / 1e3),
                Channel("override", "ERS", "", "1 while the motor may work up to 355 km/h", lambda p: self.override))
