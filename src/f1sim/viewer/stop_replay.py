"""What the crews do at every moment of a race, and a film of each stop. No graphics here."""
from __future__ import annotations

from collections import deque
from typing import NamedTuple

import numpy as np

from f1sim.race.pit_box import StopRecord
from f1sim.race.pit_crew import Work, plan_work
from f1sim.race.pitstops import BOX_BRAKING

BEFORE_S, AFTER_S = 6.0, 5.0      # of a stop that are kept
COMES_S = 8.0                     # before the car stands, the crew leaves the garage
KEPT_S = 90.0                     # of the last steps, until a stop is complete

_WAITING = plan_work(np.random.default_rng(0), 2.5)    # places to take up before it is known how the stop will go


class Crew(NamedTuple):
    car: int
    box: int
    t: float          # s since the car stood still; below zero: until it will
    work: Work
    held: bool        # ready, but it may not go yet
    old: int          # compounds
    new: int


class Clip(NamedTuple):
    record: StopRecord
    times: np.ndarray
    poses: np.ndarray         # (steps, cars, 7) as RaceView draws them
    compounds: np.ndarray     # (steps, cars)
    crews: list[list[Crew]]


def _until_stopped(metres: float, v: float) -> float:
    """Seconds that a car needs for the rest of its way to the box."""
    v = max(v, 0.5)
    braking = v * v / (2 * BOX_BRAKING)
    return 2 * metres / v if metres < braking else (metres - braking) / v + v / BOX_BRAKING


def crews_at_work(race) -> list[Crew]:
    """One for each box with a car that stands there, that comes to it or that just left."""
    pits = race.pits
    if pits is None or pits.boxes is None:
        return []
    found: dict[int, Crew] = {}
    for c in sorted(np.flatnonzero(pits.inside), key=lambda c: -pits._d[c]):   # the first one in the lane first
        crew = _crew_of(race, int(c))
        if crew and (crew.box not in found or crew.t >= -COMES_S and found[crew.box].t > found[crew.box].work.total + 1.0):
            found[crew.box] = crew
    return list(found.values())


def _crew_of(race, c: int) -> Crew | None:
    pits, boxes = race.pits, race.pits.boxes
    now, work, box, old = boxes._now[c], boxes.work[c], int(pits._box(c)), int(race.sim.condition.state.compound[c])
    if "released" in now:
        t = work.total + race.t - now["released"]
        return Crew(c, box, t, work, False, now["old"], now["new"]) if t < work.total + AFTER_S else None
    if work is not None and "stopped" not in now:    # past the second limit line
        return None
    new = int(pits.calls[c]) if pits.calls[c] >= 0 else old
    if work is None:
        left = _until_stopped(float(pits.lane.box_d[box] - pits._d[c]), float(race.sim.v[c]))
        return Crew(c, box, -left, _WAITING, False, old, new) if 0 < left < COMES_S else None
    stood = float(pits._stand[c])
    return Crew(c, box, min(stood, work.total), work, stood > work.total + race.sim.dt, old, new)


class StopRecorder:
    """Call `after_step` after every step with the poses that are drawn. `clips`: a film of every stop, oldest first."""

    def __init__(self, race):
        self.race, self.now, self.clips = race, [], []
        self._steps: deque = deque(maxlen=int(KEPT_S / race.sim.dt))
        self._filmed = 0

    def after_step(self, poses: np.ndarray) -> None:
        race = self.race
        if race.pits is None or race.pits.boxes is None:
            return
        before = {crew.car: crew.t for crew in self.now}
        # a car that has to slow down on its way does not send its crew back
        self.now = [crew._replace(t=max(crew.t, min(before.get(crew.car, crew.t), 0.0))) if crew.t < 0 else crew for crew in crews_at_work(race)]
        self._steps.append((race.t, poses.astype(np.float32), race.sim.condition.state.compound.astype(np.int8), self.now))
        records = race.pits.boxes.records
        if len(records) > self._filmed and race.t >= records[self._filmed].released + AFTER_S:
            self._keep(records[self._filmed])
            self._filmed += 1

    def _keep(self, record: StopRecord) -> None:
        steps = [step for step in self._steps if record.stopped - BEFORE_S <= step[0] <= record.released + AFTER_S]
        if len(steps) > 1:
            times, poses, compounds, crews = zip(*steps)
            self.clips.append(Clip(record, np.array(times), np.array(poses), np.array(compounds), list(crews)))
