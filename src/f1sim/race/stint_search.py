"""The search behind strategy.py: the fastest legal set of stops for the laps that are left, worked out from the last lap back.

Every combination is covered. A lap may cost its own time to stop in, the first laps may be slow ones behind a safety car, a set may
have a limit of laps, and a team may have few sets left.
[R 1] as in strategy.py. [R 2] 2025 Qatar Grand Prix: at most 25 laps a set, laps under the safety car count, laps to the grid and
    after the flag do not (Pirelli's statement, racefans.net/2025/11/17/f1-limits-drivers-to-just-25-laps-per-set-of-tyres-for-qatar-grand-prix).
    Slicks only: motorsport.com/f1/news/how-pirelli-tyre-limit-will-work-at-f1-qatar-gp/10780086
[M] SLOW_WEAR: see docs/FEATURES.md, "Pit wall".
"""
from __future__ import annotations

from itertools import product
from typing import NamedTuple

import numpy as np

from f1sim.car.condition_params import COMPOUNDS, HARD, MEDIUM, SOFT

SLICKS = (SOFT, MEDIUM, HARD)
FORMS = 16                                  # sets of 4 facts: soft, medium, hard, treaded tyre used
TREADED = 8
ENOUGH_SETS = 3                             # nobody plans to fit more sets of one compound than this
MAX_SET_LAPS = {"Lusail": 25}               # [R 2] in 2025, no other circuit
SLOW_WEAR = 0.35                            # wear of a lap behind the safety car as a share of a racing lap


def compound_id(compound) -> int:
    kind = COMPOUNDS.get(compound, compound)
    if kind not in COMPOUNDS.values():
        raise ValueError(f"unknown compound {compound!r}")
    return int(kind)


class Plan(NamedTuple):
    time: float                  # s for all the laps, stops included
    compounds: tuple[int, ...]   # one per stint driven; tyres taken off before the next lap are not listed
    stops: tuple[int, ...]       # laps done when each stop is made; 0 is before the next lap


def legal(form: int, stops: int, min_stops: int = 0, two_compounds: bool = True) -> bool:
    """May the race end like this? `form` has one bit per dry compound used, and one for any treaded tyre [R 1]."""
    return stops >= min_stops and (not two_compounds or form >= TREADED or form.bit_count() >= 2)


def form_of(compounds) -> int:
    form = 0
    for compound in compounds:
        form |= min(1 << compound_id(compound), TREADED)
    return form


def _states(form: int, sets) -> tuple[np.ndarray, np.ndarray]:
    """What a car may have used by a later stop: (form of each state, state after fitting each compound, -1 if it cannot).

    Without `sets` a state is just the form. With them it counts the slicks fitted from now on, so that none is planned twice when
    one set is left. The car is in state `form`, or 0 with `sets`."""
    kinds = range(len(COMPOUNDS))
    if sets is None:
        return np.arange(FORMS), np.array([[f | form_of([k]) for k in kinds] for f in range(FORMS)])
    most = [min(int(sets[k]), ENOUGH_SETS) for k in SLICKS]
    states = list(product(*(range(m + 1) for m in most), (0, 1)))
    number = {state: i for i, state in enumerate(states)}
    forms = [form | form_of([k for k in SLICKS if state[k]]) | TREADED * state[3] for state in states]
    after = np.full((len(states), len(kinds)), -1)
    for i, state in enumerate(states):
        for k in kinds:
            fitted = list(state)
            fitted[min(k, 3)] = fitted[k] + 1 if k in SLICKS else 1
            after[i, k] = number.get(tuple(fitted), -1) if k in SLICKS or sets[k] > 0 else -1
    return np.array(forms), after


class Search:
    """`best[i, state, n]` is the time from lap i on (without the stop that fits the tyres), after n stops. `choice` holds the
    compound and the length of the stint. `form`: raced so far. `pit_loss`: s of a stop, one number or one for each lap it is made
    before. `slow`: laps from now on behind a safety car, where every tyre is as quick and wears little."""

    def __init__(self, model, laps: int, pit_loss, water, compounds, min_stops: int, two_compounds: bool, form: int = 0,
                 sets=None, max_laps: int | None = None, slow: int = 0):
        self.model, self.laps, self.max_laps = model, laps, max_laps
        self.loss = np.broadcast_to(np.asarray(pit_loss, dtype=float), (laps + 1,))
        self.water = np.broadcast_to(np.asarray(water, dtype=float), (laps,))
        self.fuel = model.fuel_per_lap * np.arange(laps, 0, -1)
        self.slow = np.arange(laps) < slow
        self._worn = np.concatenate([[0.0], np.cumsum(np.where(self.slow, SLOW_WEAR, 1.0))])
        self.cap = min_stops  # more stops than this need not be told apart
        self.now = form if sets is None else 0
        forms, self.next = _states(form, sets)
        self.end = np.array([[0.0 if legal(int(f), n, min_stops, two_compounds) else np.inf for n in range(self.cap + 1)] for f in forms])
        self.best = np.full((laps, len(forms), self.cap + 1), np.inf)
        self.choice = np.zeros((laps, len(forms), self.cap + 1, 2), dtype=int)
        for i in range(laps - 1, -1, -1):
            for kind in compounds:
                self._try(i, kind)

    def _try(self, i: int, kind: int) -> None:
        """Fit `kind` at lap i, from every state and number of stops at once."""
        after = self.next[:, kind]
        here = np.flatnonzero(after >= 0)
        if not len(here):
            return
        made, after = np.minimum(np.arange(self.cap + 1) + 1, self.cap), after[here]
        rest = self.loss[i + 1:self.laps, None, None] + self.best[i + 1:][:, after][:, :, made]
        total = self.stint(i, kind, 0)[:, None, None] + np.concatenate([rest, self.end[after][None]])
        length, time = np.argmin(total, axis=0) + 1, np.min(total, axis=0)
        better = np.zeros(self.best[i].shape, dtype=bool)
        better[here] = time < self.best[i][here]
        inside = better[here]
        self.best[i][better] = time[inside]
        self.choice[i][better] = np.column_stack([np.full(inside.sum(), kind), length[inside]])

    def stint(self, i: int, kind: int, age: int, spared: float = 0.0) -> np.ndarray:
        """Time of stints of 1, 2, ... laps from lap i on, up to the flag. `spared`: laps of wear that slow laps saved the set."""
        ages = np.maximum(age - spared, 0.0) + self._worn[i:-1] - self._worn[i]
        water = self.water[i:]
        behind_sc = self.model.base * self.model.on_water(kind, water)
        total = np.cumsum(np.where(self.slow[i:], behind_sc, self.model.lap_time(kind, ages, self.fuel[i:], water)))
        if self.max_laps is not None and kind in SLICKS:
            total[max(self.max_laps - age, 0):] = np.inf
        return total

    def stop_now(self, pit_loss: float | None = None) -> Plan:
        """`pit_loss`: of this stop, if it differs from that of the later ones."""
        n, loss = min(1, self.cap), float(self.loss[0]) if pit_loss is None else pit_loss
        return self._follow(float(loss + self.best[0, self.now, n]), (), (0,), 0, self.now, n)

    def free(self) -> Plan:
        """A free choice of tyres at the start."""
        return self._follow(float(self.best[0, self.now, 0]), (), (), 0, self.now, 0)

    def stay(self, kind: int, age: int, spared: float = 0.0) -> Plan:
        """At least one more lap on the tyres that are on the car."""
        later = self.loss[1:self.laps] + self.best[1:, self.now, min(1, self.cap)]
        total = self.stint(0, kind, age, spared) + np.append(later, self.end[self.now, 0])
        k = int(np.argmin(total))
        stops = (k + 1,) if k + 1 < self.laps else ()
        return self._follow(float(total[k]), (kind,), stops, k + 1, self.now, min(1, self.cap))

    def _follow(self, time: float, compounds: tuple, stops: tuple, i: int, state: int, n: int) -> Plan:
        """Read the chosen stints back, from a car that fits new tyres at lap i."""
        while i < self.laps and np.isfinite(time):
            kind, length = (int(v) for v in self.choice[i, state, n])
            i, state, n = i + length, int(self.next[state, kind]), min(n + 1, self.cap)
            compounds, stops = (*compounds, kind), (*stops, i) if i < self.laps else stops
        return Plan(time, compounds, stops)
