"""Where on a lap the electric motor should help, and how much a lap can afford (used by sim/power_unit.py).

Energy E at speed v adds E / (m v) of speed, and that saves time ~ 1 / v^2 for each metre until the next braking
point. So a joule is worth ~ (metres to the next braking point) / v^3: much at the start of a long straight, nothing
at its end, where the gain is braked away [P].
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from f1sim.car.condition_params import ConditionParams

BRAKING = -2.0               # m/s^2 in the speed profile: below this the car brakes, above it only meets a hill [E]
CORNERING = 0.8              # share of the cornering grip in use above which full throttle is not possible [E]
KEPT_CHARGE = 0.6            # charge at the line that a race aims for: room to defend and room to recover [E]
CORRECTION = 0.4             # share of the distance to it that one lap makes up [E]
FADE_J = 0.8e6               # J of the plan over which the battery fades out, instead of a cut from full to nothing [E]
LEAST_USED = 0.5             # a car that spends less of its joules than this was held up, and the plan is not to blame [E]
INCOME_SMOOTH = 0.5          # exponential smoothing weight on per-lap measured income to damp full-store clipping [E]


class LapPlan(NamedTuple):
    cost: np.ndarray  # J of battery spent once every better place has been used; infinite where the motor is no use
    income: float     # J that a lap gives back, as far as can be told beforehand
    braked: float = 0.0  # the part of it that comes from the brakes, all there is if the turbine always feeds the motor


def lap_plan(track, car, speed: np.ndarray, p: ConditionParams) -> LapPlan:
    """For a car lapping `track` at `speed` (m/s per station). Places where the tyres, not the power, limit the car
    are left out."""
    s, after = track.s, np.roll(speed, -1)
    ds = np.append(np.diff(s), track.length - s[-1])
    seconds = 2 * ds / (speed + after)
    braking = (after**2 - speed**2) / (2 * ds) < BRAKING
    cornering = speed**2 * np.abs(track.curvature) > CORNERING * car.grip(speed)
    flat_out = ~braking & ~cornering & (car.traction_pedal(speed, 1.0) >= 1)

    ahead = np.full(len(s), track.length)
    if braking.any():
        starts = np.append(s[braking], s[braking][0] + track.length)
        ahead = starts[np.searchsorted(starts, s)] - s
    value = np.where(flat_out, ahead / speed**3, 0.0)

    recovered = min(p.harvest_limit, p.mguk_power * p.mguk_efficiency * seconds[braking].sum())
    income, battery = recovered + p.mguh_power * seconds[flat_out].sum(), 1.0
    if p.mguh_direct > 0:  # the MGU-H gives part of it while the motor works, and only the rest is battery
        battery = max(1 - p.mguh_direct * p.mguh_power * p.mguk_efficiency / p.mguk_power, 1e-3)
        income = income * battery
    income = min(p.deploy_limit, income)
    best = np.argsort(-value)
    cost = np.empty(len(s))
    cost[best] = np.cumsum(seconds[best]) * p.mguk_power / p.mguk_efficiency * battery
    return LapPlan(np.where(value > 0, cost, np.inf), income, min(p.deploy_limit, recovered))


def deployment_plan(track, car, speed: np.ndarray, p: ConditionParams) -> np.ndarray:
    """True at the stations where the motor should help, until they use up what a lap gives back."""
    plan = lap_plan(track, car, speed, p)
    return plan.cost <= plan.income


def fading_share(cost: np.ndarray, joules: np.ndarray, direct: np.ndarray) -> np.ndarray:
    """Share of the motor (0..1) at places of the plan. `direct`: the share that the turbine gives for nothing.

    The rules cap the motor at 120 kW and the battery at 4 MJ a lap [R]; how a team spreads them is its own choice. Real
    race laps lose 60 to 90 kW late on long straights, not the 105 kW of the whole motor [M] (tools/check_power.py): the
    battery fades out while the MGU-H goes on feeding the motor. Without such a feed (`direct` 0) the old cut remains."""
    planned = np.isfinite(cost)
    battery = np.clip((joules - np.where(planned, cost, np.inf)) / FADE_J + 0.5, 0.0, 1.0)
    return np.where(direct > 0, np.where(planned, direct + (1 - direct) * battery, 0.0), cost <= joules)


class Budget:
    """J each car may spend this lap: what the last lap gave back, and a share of what it has too much or too little.
    The plan's guess of the income is good for the first lap only: traffic, fuel and weather change it.

    A driver who manages his battery (race/battery.py) says with `aim` how much he wants to keep, and how fast to get there.
    That counts at once, also in the middle of a lap. Without a driver every car keeps to KEPT_CHARGE."""

    def __init__(self, income: np.ndarray, capacity: np.ndarray, most: np.ndarray):
        self.joules, self._capacity, self._most = income.copy(), capacity, most
        self._base_income, self._income = income.copy(), income.copy()
        self._laps = np.zeros(len(income), dtype=np.int64)
        self._spent, self._charge = np.zeros(len(income)), capacity.copy()
        self._kept: np.ndarray | None = None        # share of the store, once a driver aims at one
        self._haste = np.full(len(income), CORRECTION)
        self._sum, self._steps = np.zeros((2, len(income)))   # of the charge in this lap
        self.level = capacity.copy()                # J: mean charge of the last lap, carried on to its end
        self._used = np.ones(len(income))           # share of its joules that a car finds the full throttle to spend

    def aim(self, kept: np.ndarray, haste: np.ndarray) -> None:
        """For every car: the share of the store to keep on average (0: none at the line), and the share of the distance to it that one lap makes up."""
        self._kept, self._haste = kept, haste

    def update(self, laps: np.ndarray, deployed: np.ndarray, charge: np.ndarray) -> None:
        """Before each step, with the laps done, J spent since the line and J in the battery."""
        crossed = laps == self._laps + 1
        if crossed.any():
            measured = self._spent + charge - self._charge
            self._income = np.where(crossed, (1.0 - INCOME_SMOOTH) * self._income + INCOME_SMOOTH * measured, self._income)
            if self._kept is None:
                wanted = self._income + CORRECTION * (charge - KEPT_CHARGE * self._capacity)
                self.joules = np.where(crossed, np.clip(wanted, 0.0, self._most), self.joules)
            else:
                used = np.clip(self._spent / np.maximum(self.joules, 1.0), LEAST_USED, 1.0)
                self._used = np.where(crossed, 0.5 * (self._used + used), self._used)
            level = self._sum / np.maximum(self._steps, 1) + 0.5 * (charge - self._charge)
            self.level = np.where(crossed, np.clip(level, 0.0, self._capacity), self.level)
            self._charge = np.where(crossed, charge, self._charge)
            self._sum[crossed] = self._steps[crossed] = 0.0
        self._sum += charge
        self._steps += 1
        if self._kept is not None:
            now = np.where(self._kept > 0, self.level, self._charge)   # to end empty, what counts is what is there at the line
            wanted = self._income + self._haste * (now - self._kept * self._capacity)
            self.joules = np.clip(wanted, 0.0, self._most) / self._used
        self._laps, self._spent = laps.copy(), deployed.copy()

    def renew(self, c: int, charge: float) -> None:
        self._laps[c], self._spent[c], self._charge[c], self._used[c] = 0, 0.0, charge, 1.0
        self.level[c], self._sum[c], self._steps[c] = charge, 0.0, 0.0
        self._income[c] = self.joules[c] = self._base_income[c]
