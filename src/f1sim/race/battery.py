"""How a driver uses the battery over a race: when to spend it, when to fill it again.

Nobody gains from a full battery: what the brakes and the turbine give is then lost. In free air a driver spends what each
lap gives back and keeps about half for a fight. In a fight, with a rival within reach in front or behind, he spends down
to a reserve, fills up again and spends again. On the last laps he spends all of it. Where on the lap the energy goes is
the plan of sim/energy_plan.py; this only says how much is to be left. Teams do not publish the charge of their
batteries, so the levels here are estimates [E]. On for `f1-2025-calibrated` and `f1-2026`.
"""
from __future__ import annotations

import numpy as np

from f1sim.sim.energy_plan import Budget
from f1sim.sim.motor_2026 import Motor2026
from f1sim.sim.power_unit import PowerUnit

FREE_AIR = 0.5             # share of the store kept in free air [E]
FILLED, RESERVE = 0.65, 0.2   # in a fight: spend from the first down to the second, then fill up again [E]
OVERSHOOT = 0.1            # aim this far beyond them, or the last bit would take many laps [E]
ATTACK_S, DEFEND_S = 1.5, 0.6   # s to a rival in front, and to one behind, from which it is a fight [E]
APART = 1.4                # times that distance and it is over [E]
HASTE, SPENDING, FILLING = 0.4, 0.5, 0.2   # share of the distance to the aim that a lap makes up. A lap with little battery
                           # loses more than a lap with much of it wins, so filling goes slowly [E]
QUICKER_2026 = 2.5         # times that haste in 2026: a lap spends more than the whole store [E]
LAST_LAPS = 3              # over these the battery is emptied [E]


class BatteryUse:
    def __init__(self, race):
        n = race.sim.n_cars
        self._race = race
        self._motor = next((e for e in race.sim.effects if isinstance(e, Motor2026)), None)
        self._unit = next((e for e in race.sim.effects if isinstance(e, PowerUnit)), None)
        self.fighting = np.zeros(n, dtype=bool)
        self.filling = np.zeros(n, dtype=bool)     # in a fight, after the reserve was reached

    def update(self, chasing: np.ndarray) -> None:
        """Once per step. `chasing`: right behind a slower car, before a braking zone."""
        budget = self._budget()
        if budget is None:
            return
        condition = self._race.sim.condition
        store = np.array([p.store_capacity for p in condition.car_params])
        charge = condition.state.charge / store
        level = charge if self._motor is None else budget.level / store   # in 2026 the charge swings by half the store in every lap
        near, in_front = self._closeness()
        self.fighting = near < np.where(self.fighting, APART, 1.0)
        chasing_front = in_front < APART
        self.filling = self.fighting & np.where(self.filling, level < FILLED, level < RESERVE)
        kept = np.where(self.fighting, np.where(self.filling, FILLED + OVERSHOOT, RESERVE - OVERSHOOT), FREE_AIR)
        haste = np.where(self.fighting, np.where(self.filling, FILLING, SPENDING), HASTE)
        if self._motor is None:     # what the attack spends on the straights (`Boost`) must not be gone before
            saves = self.fighting & ~self.filling & chasing_front
            kept, haste = np.where(saves, FILLED, kept), np.where(saves, HASTE, haste)
        if self._motor is not None:
            haste = np.minimum(QUICKER_2026 * haste, 1.0)
        to_go = self._race.laps - self._race.laps_done
        last = to_go <= LAST_LAPS
        budget.aim(np.where(last, 0.0, kept), np.where(last, 1 / np.maximum(to_go, 1), haste))
        if self._motor is not None:
            self._motor.override = chasing & (charge > RESERVE)

    def _budget(self) -> Budget | None:
        source = self._motor or self._unit
        return None if source is None or not self._race.sim.wearing else source.budget

    def _closeness(self) -> tuple[np.ndarray, np.ndarray]:
        """Time to the nearest rival, and to the nearest one in front, as a share of the time from which it is a fight. A car of another lap is no rival."""
        race = self._race
        gap = (race.distance[None, :] - race.distance[:, None]) / np.maximum(race.sim.v, 10.0)[:, None]  # [me, other] s
        apart = np.where(gap > 0, gap / ATTACK_S, -gap / DEFEND_S)
        apart[:, race.absent] = np.inf
        np.fill_diagonal(apart, np.inf)
        return apart.min(axis=1), np.where(gap > 0, apart, np.inf).min(axis=1)
