"""Everything round a stop besides the work itself: the release into the lane, a team mate in the box, the sets of tyres, cars
that are too fast at the limit line, and a record of every stop. Belongs to PitStops; on with Realism.pit_crew.

[E] unless marked. Penalties: speeding by the FIA's guidelines of 14 May 2025 [R]: less than 6 km/h over 5 s, up to 15 km/h a
drive-through. An unsafe release: 5 s [E]. Left out: a wheel that is not fixed, and the stop of a car that lost one.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .control import SAFETY_CAR, VSC, VSC_ENDING
from .penalties import DRIVE_THROUGH, FIVE
from .pit_crew import CREWS, Work, crew_luck, plan_work
from .teams import team_mates, team_of
from .pitstops import BOX_PULLING, QUEUE_M, STAND_S
from .slow_stops import standing_time

WRONG_WAVE = 0.05          # of the releases with a car coming, the share that is waved out all the same
SPEEDING, OVER_KMH = 0.01, (1.0, 8.0)  # share of the entries, and how much too fast
OVER_FOR_M, SMALL_KMH = 40.0, 6.0
NEXT_SET_S = 3.0           # between the two cars of a team: the first one leaves, the new wheels are brought
CROWD_S = 0.6              # that each car on its way to its box costs the next one: held at the release, slowed in the lane
ROAD_MPS = 50.0            # to turn metres between the two into seconds
SETS = (3, 2, 2, 4, 3)     # new and little used sets left for the race: soft, medium, hard, intermediate, wet
DRAWS = (np.arange(400) + 0.5) / 400


class StopRecord(NamedTuple):
    """Times in seconds of the race. `lane` and `stand` as OpenF1 counts them, without a penalty served at the box."""
    car: int
    lap: int
    entered: float       # at the first limit line
    stopped: float
    released: float
    left: float          # at the second limit line
    penalty: float       # s served before the work
    queued: float        # s behind the other car of the team
    held: float          # s ready, but with traffic in the lane
    unsafe: bool
    over_kmh: float
    old: int
    new: int
    age: int             # laps on the old set
    work: Work

    @property
    def lane(self) -> float:
        return self.left - self.entered

    @property
    def stand(self) -> float:
        return self.released - self.stopped - self.penalty


class PitBoxes:
    """`work`: what is being done on each car, None without a stop. `records`: every finished stop, oldest first."""

    def __init__(self, race):
        n, pits = race.sim.n_cars, race.pits
        self.race, self.pits, self.error = race, pits, WRONG_WAVE
        self.records: list[StopRecord] = []
        self.breaches: list[tuple[int, str, str]] = []    # (car, penalty, reason), until race control has read them
        self.work: list[Work | None] = [None] * n
        self.road_share = 1.0                             # of the ideal speed that race control allows on the road
        self.over = np.zeros(n)                           # m/s too fast at the limit line
        self.sets = np.tile(SETS, (n, 1))
        self.sets[np.arange(n), race.sim.condition.state.compound] -= 1
        expected = [float(np.mean(standing_time([crew_luck(team, u) for u in DRAWS]))) for team in range(CREWS)]
        self.expected = np.array([expected[team_of(c, n)] for c in range(n)])
        self._mate = team_mates(n)
        self._now: list[dict] = [{} for _ in range(n)]

    def _luck(self, kind: int, c: int) -> np.random.Generator:
        return np.random.default_rng([self.race.seed, kind, int(c), int(self.pits.stops[c])])

    def report(self, control) -> None:
        """Race control hears of what happened in the lane, and the pit wall how slow the road is."""
        share = {SAFETY_CAR: control.params.sc_share, VSC: control.params.vsc_share, VSC_ENDING: control.params.vsc_share}
        self.road_share = share.get(control.state, 1.0)
        for c, penalty, reason in self.breaches:
            control.give(c, penalty, reason)
        self.breaches.clear()

    # ---------------------------------------------------------------- for the pit wall

    def crew_loss(self, c: int) -> float:
        """Seconds that any stop costs car `c` beyond the usual one, because of its crew."""
        return float(self.expected[c] - STAND_S)

    def extra_loss(self, c: int) -> float:
        """Seconds that a stop costs car `c` now, beyond the usual one: its crew, the slow road, the team mate in the box, a full lane."""
        saved = self.pits.road_time * (1 / self.road_share - 1)
        coming = (self.pits.calls >= 0) & ~self.pits._served & self.race.running
        coming[c] = False
        return float(self.crew_loss(c) + self._wait(c) + CROWD_S * np.count_nonzero(coming) - saved)

    def _wait(self, c: int) -> float:
        race, pits = self.race, self.pits
        mate = self._mate[c]
        if mate < 0 or pits.calls[mate] < 0 or pits._served[mate] and pits.inside[mate]:
            return 0.0
        apart = race.distance[mate] - race.distance[c]
        if apart <= 0:
            return 0.0
        return max(0.0, self.expected[mate] + NEXT_SET_S - apart / max(race.sim.v[c], ROAD_MPS))

    def can_fit(self, c: int) -> tuple[int, ...]:
        return tuple(int(k) for k in np.flatnonzero(self.sets[c] > 0))

    # ---------------------------------------------------------------- along the lane

    def enter(self, c: int) -> None:
        luck, self.work[c] = self._luck(7, c), None
        kmh = luck.uniform(*OVER_KMH) if luck.random() < SPEEDING else 0.0
        self.over[c] = kmh / 3.6
        self._now[c] = {"entered": self.race.t, "over_kmh": kmh, "queued": 0.0, "lap": int(round(self.pits._laps_at_exit(c)))}
        if kmh:
            self.breaches.append((c, FIVE if kmh < SMALL_KMH else DRIVE_THROUGH, "speeding in the pit lane"))

    def move(self, c: int, d: float) -> None:
        """Car `c` is at `d` in the lane now."""
        now, lane, t = self._now[c], self.pits.lane, self.race.t
        if d < lane.limit_start:
            now["entered"] = t
        if d > lane.limit_start + OVER_FOR_M:
            self.over[c] = 0.0
        if not self.pits._served[c] and self._behind_mate(c, d):
            now["queued"] += self.race.sim.dt
        if d >= lane.limit_end and "work" in now:
            self.records.append(StopRecord(car=int(c), left=t, **now))
            self._now[c] = {}

    def _behind_mate(self, c: int, d: float) -> bool:
        pits = self.pits
        same = [o for o in np.flatnonzero(pits.inside) if o != c and pits._box(o) == pits._box(c) and pits._d[o] > d]
        return any(pits._d[o] - d < QUEUE_M + 0.5 for o in same)

    def start(self, c: int, total: float, nose_s: float) -> None:
        """The car stands."""
        self.work[c] = plan_work(self._luck(5, c), total, nose_s)
        self._now[c] |= {"stopped": self.race.t, "unsafe": False}

    def may_go(self, c: int) -> bool:
        """The work is done: may the car leave? Asked in every step."""
        now = self._now[c]
        if now["unsafe"] or not self._traffic(c):
            return True
        if "waved" not in now:
            now["waved"] = self._luck(6, c).random() < self.error
            if now["waved"]:
                now["unsafe"] = True
                self.breaches.append((c, FIVE, "unsafe release"))
        return now["waved"]

    def _traffic(self, c: int) -> bool:
        """A car in the lane that would have to brake, or that is just passing."""
        pits, v = self.pits, self.race.sim.v
        for o in np.flatnonzero(pits.inside):
            if o == c or pits._box(o) == pits._box(c) or pits._stand[o] > 0 and not pits._served[o]:
                continue
            gap = pits._d[c] - pits._d[o]
            turns_in = not pits._served[o] and pits.lane.box_d[pits._box(o)] < pits._d[c]
            if not turns_in and -QUEUE_M < gap < v[o] ** 2 / (2 * BOX_PULLING) + QUEUE_M:
                return True
        return False

    def leave_box(self, c: int, old: int, new: int) -> None:
        now, work, t = self._now[c], self.work[c], self.race.t
        now.pop("waved", None)
        stood = self.pits._stand[c]
        now |= {"released": t, "penalty": max(0.0, t - now["stopped"] - stood), "held": max(0.0, stood - work.total), "old": old,
                "new": new, "age": int(self.race.sim.condition.state.tyre_laps[c]), "work": work}
        if now["penalty"] < 2 * self.race.sim.dt:
            now["penalty"] = 0.0
        if now["held"] < 2 * self.race.sim.dt:
            now["held"] = 0.0
        self.sets[c, new] -= 1
