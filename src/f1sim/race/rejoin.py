"""What a pit stop really costs: the seconds in the lane, the slow road beside it, and the cars that it drops you behind.

`PitWall` belongs to PitStops and gives `strategy.decide` the cost of a stop now and of one in each later lap.

On a free road a stop costs its seconds. Cars that come past meanwhile hold the driver up afterwards: with tyres that are `faster` s a
lap better the way past one of them takes 1 / p laps, each of which loses `faster`. No more than that advantage can be lost, so new
tyres stuck in traffic gain nothing. Behind a safety car the seconds come back in the queue, and only the places are lost.

[R] a car 1.0 s a lap faster gets past in 11% of the laps that it spends behind another: 131,000 pairs of cars, arxiv.org/html/2607.06495v1
[R] overtakes a race 2023 to 2026, f1-race-review.com/stats/best-track-by-overtakes (a private site; read 2026-12-22)
[P] the road beside the lane takes longer for everybody at the speed that race control allows; that alone makes a stop cheaper then
[E] the rest
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .stint_search import MAX_SET_LAPS, SLICKS, SLOW_WEAR, form_of, legal
from .strategy import PLACE_WORTH, decide

OVERTAKES = {              # [R] a race
    "LasVegas": 84.2, "Catalunya": 65.5, "Sakhir": 62.3, "YasMarina": 61.2, "Monza": 58.8, "Budapest": 54.0, "Spielberg": 52.8,
    "MexicoCity": 50.5, "Shanghai": 50.3, "Suzuka": 48.0, "Miami": 47.8, "Austin": 47.0, "Imola": 45.0, "Zandvoort": 44.8, "SaoPaulo": 42.8,
    "Spa": 42.8, "Silverstone": 37.5, "Lusail": 37.2, "Melbourne": 37.0, "Baku": 36.0, "Singapore": 35.2, "Jeddah": 35.0, "Montreal": 34.0,
    "Monaco": 9.2}
USUAL_OVERTAKES = 46.0     # [R] mean of all races there
RACE_M, MONACO_M = 305e3, 260e3   # [R] length of a race
PASS_AT_ONE_S = 0.11       # [R]
LAPS_TO_THEIR_STOP = 5     # a car that has yet to stop is in the way for this long [E]
LOOK_LAPS = 10             # the gaps of today are carried this far ahead [E]
SLOW_LAPS = 4              # that a safety car is out for in all, as far as the pit wall can know [E]
WAIT_LAPS = 5              # that traffic may put off a stop which would be the fastest on a free road [E]
QUEUE_S = 1.0              # between cars at a restart [E]


def pass_rate(track: str, lap_m: float) -> float:
    """-ln(share of laps without a pass) for each s a lap of advantage. Laps of a real race, whatever the length of this one."""
    laps = (MONACO_M if track == "Monaco" else RACE_M) / lap_m
    usual_laps = 57.0      # [R] mean of the 24 races of 2025, rounded
    share = OVERTAKES.get(track, USUAL_OVERTAKES) / laps / (USUAL_OVERTAKES / usual_laps)
    return float(-np.log(1 - PASS_AT_ONE_S) * share)


def held_up(faster, rate: float) -> np.ndarray:
    """s lost behind one car until the way past is found."""
    faster = np.maximum(faster, 1e-6)
    return faster / -np.expm1(-rate * faster)


def traffic(loss, gap, faster, stays, laps_left, rate: float, bunched: bool = False,
            place_worth: float = PLACE_WORTH) -> np.ndarray:
    """s that traffic adds to a stop, one row per moment to stop. `gap` (moments, cars): s that each car is behind now, not above 0 for
    one that is in front. `faster`: s a lap by which new tyres beat its own. `stays` (cars): it has made its last stop. `bunched`: a queue
    forms after a stop at the first of the moments, so no car is out of reach."""
    loss, laps_left = np.asarray(loss, dtype=float)[:, None], np.asarray(laps_left, dtype=float)[:, None]
    lost = (gap > 0) & (gap < loss)
    faster = np.maximum(faster, 0.0)
    laps = np.where(stays, laps_left, np.minimum(laps_left, LAPS_TO_THEIR_STOP))
    apart = np.where(bunched & (np.arange(len(loss))[:, None] == 0), 0.0, loss - gap)
    met = lost & (apart < faster * laps)                # others have gone before this car is there
    held = np.minimum(held_up(faster, rate), faster * laps) * met
    return np.minimum(held.sum(axis=1), (faster * laps * met).max(axis=1, initial=0.0)) + place_worth * (lost & stays).sum(axis=1)


class PitWall:
    """`due`: cars that still have a stop to make, as their own pit walls see it. `spared`: laps of wear saved by slow laps."""

    def __init__(self, pits):
        n = pits.race.sim.n_cars
        self.pits, self.rate = pits, pass_rate(pits.race.sim.names[0], pits.race.sim.tracks[0].length)
        self.max_age = MAX_SET_LAPS.get(pits.race.sim.names[0])
        self.due, self.spared = np.ones(n, dtype=bool), np.zeros(n)
        self.queues = False                             # behind a safety car that stays out: lost seconds come back
        self.period, self._slow_since = 0, None         # which slow-down this is, and the race distance at which it began
        self._stopped_in = np.full(n, -1)
        self._fitted = np.zeros(n)
        self._waited, self._free = np.zeros(n, dtype=int), np.full((n, 2), np.nan)    # laps; s of a stop now and later without traffic

    @property
    def slow(self) -> bool:
        return self._slow_since is not None

    def update(self, gained: np.ndarray) -> None:
        """Once per step. `gained`: m driven by each car."""
        pits = self.pits
        slow = bool((pits.neutral_share < 1.0).any())
        if slow != self.slow:
            self._slow_since = pits.race.t if slow else None
            self.period += slow
        self.spared[pits._fitted_at != self._fitted] = 0.0
        self._fitted = pits._fitted_at.copy()
        self.spared += np.where(pits.neutral_share < 1.0, (1 - SLOW_WEAR) * gained / pits._lap, 0.0)

    def noted(self, c: int, call) -> None:
        self.due[c] = getattr(call, "to_come", 0) > 0       # a strategist of one's own need not say

    def patience(self, c: int, now, call, model):
        """`call`, or a stop all the same for a car that has waited WAIT_LAPS for a gap. The forecast has the cars behind go by within a few
        laps; when they cannot, the gap stays a few laps away and the car never came in (Sao Paulo, 60 laps on one set [M])."""
        if self.slow or call.pit or now.laps_left == 0 or np.isnan(self._free[c]).any():
            self._waited[c] = 0
            return call
        due, later = self._free[c]
        free = decide(replace(now, pit_loss=float(due), pit_loss_later=float(later)), model)
        self._waited[c] = self._waited[c] + 1 if free.pit else 0
        return free if self._waited[c] > WAIT_LAPS else call

    def served(self, c: int) -> None:
        self._stopped_in[c] = self.period if self.slow else -1

    def been_in(self, c: int) -> bool:
        """Whether car c has stopped in this slow-down already."""
        return self.slow and self._stopped_in[c] == self.period

    def slow_laps(self, share: float) -> int:
        """Laps that the safety car is likely to stay out from now on."""
        if not self.queues:
            return 0
        since = self.pits.race.t if self._slow_since is None else self._slow_since   # a car may ask in the very step in which it comes out
        gone = (self.pits.race.t - since) * share / self.pits.model.base
        return max(1, SLOW_LAPS - int(gone))

    def costs(self, c: int, usual: float, extra: float, laps_left: int) -> tuple[float, tuple[float, ...]]:
        """(s that a stop now costs car c, the same one lap later, two laps later and so on). `usual`: s of any stop with its crew,
        `extra`: of one now besides that."""
        pits = self.pits
        share = min(float(pits.neutral_share[c]), 1.0)
        saved = pits.road_time * (1.0 / max(share, 0.2) - 1.0)
        now = max(0.0, usual + extra - saved)
        moments = np.arange(max(min(laps_left, LOOK_LAPS + 1), 1))
        gap, faster, stays = self._others(c, moments, share)
        losses = np.where(moments == 0, now, usual)
        added = traffic(losses, gap, faster, stays, laps_left - moments, self.rate, self.queues)
        if self.queues:
            passed = np.count_nonzero((gap[0] > 0) & (gap[0] < now))
            now = min(now, QUEUE_S * passed)
        later = usual + added[1:]
        self._free[c] = now, usual
        return now + float(added[0]), tuple(later.tolist()) or (usual,)

    def _others(self, c: int, moments: np.ndarray, share: float):
        """What `traffic` needs, for every car that could come past. A car with a stop to come is not in the way for good."""
        pits, race = self.pits, self.pits.race
        model, state = pits.model, race.sim.condition.state
        cars = np.flatnonzero(race.running & ~race.sim.held & np.isnan(race.finish_time) & (pits.calls < 0) & (np.arange(len(self.due)) != c))
        base = model.base
        behind = (race.distance[c] - race.distance[cars]) / pits._lap * base      # s at racing speed
        soon = np.where(behind > 0, QUEUE_S * (1 + np.argsort(np.argsort(np.where(behind > 0, behind, np.inf)))), 0.0) if self.queues else behind
        age = np.array([max(pits._age(o) - self.spared[o], 0.0) for o in cars])
        mine = max(pits._age(c) - self.spared[c], 0.0)
        time = lambda kind, ages: model.lap_time(int(kind), ages)
        own = time(state.compound[c], mine)
        tyres = pits.boxes.can_fit(c) if pits.boxes else SLICKS
        fresh = min(float(time(k, 1.0)) for k in (tyres or SLICKS))
        theirs = np.array([time(state.compound[o], a + moments) for o, a in zip(cars, age)]).reshape(len(cars), len(moments)).T
        drift = np.array([time(state.compound[o], a) - own for o, a in zip(cars, age)])
        gap = np.where(behind > 0, np.maximum(np.where(moments[:, None] == 0, behind / share, soon + moments[:, None] * drift), 0.0), 0.0)
        stays = np.array([not self.due[o] and legal(form_of([*pits.used[o], state.compound[o]]), 0) for o in cars], dtype=bool)
        return gap, theirs - fresh, stays
