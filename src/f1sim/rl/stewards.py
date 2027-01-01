"""Track limits and time penalties of training races: what they cost, and what a driver is told of them.

    stewards = Stewards(field); cost = stewards.judge(blame, harmed)      # once per step

As race/penalties.py counts in a race: three times over the track limits are free, each one after that costs 5 s, and a collision that
harms another car costs who is mainly to blame 10 s. A time penalty is paid long after a run has ended, so it costs at once what it will
be worth later. A strike costs a little of that, more with each one, as it brings the penalty nearer.
Numbers marked [E] are estimates of the training plan.
"""
from __future__ import annotations

import numpy as np

from f1sim.race.penalties import FREE_STRIKES, MOVING_MPS, PUSHED_S, SECONDS, STRIKE_PAUSE_S, FIVE, TEN

SECOND_COST = 0.1                       # a second of penalty: 5 s are worth about as much as a place [E]
STRIKE_COST = (0.03, 0.08, 0.2)         # the free ones [E]
MAINLY = 0.75                           # share of the blame from which the stewards act
STRUCK_SHARE, PENALTY_SHARE = 0.3, 0.06 # of the runs that begin with strikes, and with a penalty to serve [E]
CHANGES_PLACE_S = 5.0                   # a difference in penalties from which the place on the road says little


class Stewards:
    def __init__(self, field):
        self._field, n = field, field.sim.n_cars
        self._struck, self._pushed, self._off = np.full(n, np.inf), np.full(n, np.inf), np.zeros(n, dtype=bool)     # s since
        self._punished = np.zeros(n, dtype=bool)        # for the contact that goes on

    @property
    def _told(self):
        return self._field.aware.told

    def begin(self, c: int) -> None:
        """Car c starts a run, somewhere in a race that has gone on for a while."""
        rng, told = self._field.rng, self._told
        told.strikes[c] = rng.integers(1, 5) if rng.random() < STRUCK_SHARE else 0
        told.penalty[c] = rng.choice([SECONDS[FIVE], SECONDS[TEN]]) if rng.random() < PENALTY_SHARE else 0.0
        self._struck[c] = self._pushed[c] = np.inf
        self._off[c], self._punished[c] = self._field.sim.off[c], False

    def judge(self, blame: np.ndarray, harmed: np.ndarray) -> np.ndarray:
        """`blame`: (races, me, other), share of it for the contacts of this step. `harmed`: cars that a contact has broken or thrown out."""
        told, dt = self._told, self._field.sim.dt
        cost = np.zeros(len(harmed))
        victims = harmed.reshape(blame.shape[:2])[:, None, :]
        touched = blame + blame.swapaxes(1, 2) > 0
        guilty = (victims & (blame >= MAINLY)).any(axis=2).ravel() & ~self._punished
        self._punished = (self._punished | guilty) & touched.any(axis=2).ravel()
        told.penalty[guilty] += SECONDS[TEN]                                 # the contact itself is paid for in racing.py
        pushed = (touched & (blame < MAINLY)).any(axis=2).ravel()
        self._struck, self._pushed = self._struck + dt, np.where(pushed, 0.0, self._pushed + dt)
        sim = self._field.sim
        off = sim.off
        new = off & ~self._off & (self._struck > STRIKE_PAUSE_S) & (self._pushed > PUSHED_S) & ~sim.held & (sim.v > MOVING_MPS)
        self._struck[new], self._off = 0.0, off.copy()
        for c in np.flatnonzero(new):
            told.strikes[c] += 1
            over = told.strikes[c] > FREE_STRIKES
            told.penalty[c] += SECONDS[FIVE] * over
            cost[c] = SECOND_COST * SECONDS[FIVE] if over else STRIKE_COST[int(told.strikes[c]) - 1]
        return cost

    def places_that_change(self) -> np.ndarray:
        """(races, me, other): one of the two has so much more to serve that their order on the road will not last."""
        penalty = self._told.penalty.reshape(len(self._field.clock), -1)
        return np.abs(penalty[:, :, None] - penalty[:, None, :]) >= CHANGES_PLACE_S


__all__ = ["SECOND_COST", "STRIKE_COST", "Stewards"]
