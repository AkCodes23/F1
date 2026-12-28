"""What there is to say about a stop at every moment: how long the car stands, how long it is in the lane, what each wheel waits for, and
when it may go. No graphics here; pit_panel.py draws it. It reads the race and changes nothing.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from f1sim.race.penalties import Penalties
from f1sim.race.pit_box import StopRecord
from f1sim.race.pit_crew import JACKS, LONGEST_CLEAN_S, TYPICAL_S, WHEELS, Work

COMING, PENALTY, WORKING, HELD, GONE, THROUGH = "coming", "penalty", "working", "held", "gone", "through"
OLD, BARE, NEW, TIGHT = range(4)     # what is on a hub: the old wheel, none, the new one, the new one done up
HELD_S = 0.3                         # a shorter wait for traffic is not worth a word
KEPT_S = 6.0                         # after the lane the result stays this long
RED, GREEN = "red", "green"
LATE_S = 0.4                         # a car that still stands this long after the green light gets away slowly


class Stop(NamedTuple):
    car: int
    lap: int
    phase: str
    lane: float                      # s since the first limit line, until the second one
    stand: float = 0.0               # s the car stood, without a penalty served there
    t: float = 0.0                   # s of the work
    to_box: float = 0.0              # m
    penalty: float = 0.0             # s still to stand before the work starts
    old: int = -1                    # compounds
    new: int = -1
    age: int = 0                     # laps on the old set
    work: Work | None = None
    places: tuple[int, int] | None = None    # when it came in, and now
    released: bool = False           # the work and the wait are over


def wheels_of(stop: Stop) -> tuple[tuple[int, float | None], ...]:
    """For every wheel in the order of WHEELS: what is on its hub, and after how long it was tight."""
    if stop.work is None:
        return ((OLD, None),) * len(WHEELS)
    if stop.phase == GONE:
        return tuple((TIGHT, wheel.tight) for wheel in stop.work.wheels)
    return tuple((TIGHT, wheel.tight) if stop.t >= wheel.tight else (NEW if stop.t >= wheel.new_on else BARE if stop.t >= wheel.old_off else OLD, None)
                 for wheel in stop.work.wheels)


def light(stop: Stop) -> str:
    """The lamps over the box: red while the car has to stay, green when it may go."""
    if stop.phase == GONE:
        return GREEN
    return GREEN if stop.phase == WORKING and stop.work and stop.t >= stop.work.green else RED


def named(work: Work) -> str:
    """What went wrong, and where."""
    return work.fault.capitalize() + (f", {WHEELS[work.corner]}" if work.corner >= 0 else "")


def trouble(work: Work, t: float) -> str:
    """What goes wrong at this moment, once anybody could see it."""
    if work.fault == "slow getaway":
        seen = t > work.green + LATE_S
    elif work.corner >= 0:
        seen = TYPICAL_S < t < work.wheels[work.corner].tight
    else:
        seen = 2 * JACKS < t < work.jacks_up
    return named(work) if work.fault and seen else ""


def step_of(work: Work, t: float) -> str:
    """What the crew is doing."""
    if t < work.jacks_up:
        return "Car going up"
    for name, done in (("old_off", "Old wheels off"), ("new_on", "New wheels on"), ("tight", "Tightening")):
        if t < max(getattr(wheel, name) for wheel in work.wheels):
            return done
    if t < work.drop:
        return "New front wing" if work.nose else "Car coming down"
    return "Go" if t >= work.green else "Wait for the light"


def words(stop: Stop) -> tuple[str, str]:
    """(kind, text) of the line under the stop: "red", "green", "amber" or "" for the way through the lane."""
    if stop.phase == THROUGH:
        return "amber", "Drive-through penalty"
    if stop.phase == COMING:
        return "", f"Box in {stop.to_box:.0f} m" if stop.to_box >= 1 else "Box"
    if stop.phase == PENALTY:
        return "amber", f"Penalty: {stop.penalty:.1f} s left"
    if stop.phase == HELD:
        return RED, "Held, traffic in the lane"
    if stop.phase == GONE:
        if stop.work.fault:
            return "amber", named(stop.work)
        if stop.stand - stop.work.total > HELD_S:
            return "amber", f"Held {stop.stand - stop.work.total:.1f} s for traffic"
        return GREEN, "Good stop" if stop.stand <= LONGEST_CLEAN_S else "Released"
    wrong = trouble(stop.work, stop.t)
    return ("amber", wrong) if wrong else (light(stop), step_of(stop.work, stop.t))


def of_record(record: StopRecord, t: float) -> Stop:
    """The same for a stop that is over, as it stood at `t` of the race."""
    lane = max(min(t, record.left) - record.entered, 0.0)
    now = Stop(record.car, record.lap, COMING, lane, old=record.old, new=record.new, age=record.age, work=record.work)
    if t < record.stopped:
        return now._replace(work=None)
    if t >= record.released:
        return now._replace(phase=GONE, stand=record.stand, t=record.work.total, released=True)
    stood = t - record.stopped
    if stood < record.penalty:
        return now._replace(phase=PENALTY, penalty=record.penalty - stood)
    stood -= record.penalty
    return now._replace(phase=HELD if stood > record.work.total else WORKING, stand=stood, t=min(stood, record.work.total))


def box_time(race, c: int) -> float | None:
    """s that car `c` has stood or did stand at its box on this way through the lane; None before that."""
    pits = race.pits
    if pits is None or pits.boxes is None or not pits.inside[c]:
        return None
    now = pits.boxes._now[c]
    if "released" in now:
        return float(now["released"] - now["stopped"] - now["penalty"])
    if "stopped" in now:
        return float(pits._stand[c])
    if "entered" in now or pits.boxes.work[c] is None:
        return None
    return float(last_record(pits.boxes, c).stand)    # beyond the second limit line the stop is in the books already


def last_record(boxes, c: int) -> StopRecord | None:
    return next((record for record in reversed(boxes.records) if record.car == c), None)


class PitClock:
    """Call `after_step` after every step of the race. `of` says what to show of one car. `book`: the penalties that are served at the box."""

    def __init__(self, race, book: Penalties | None = None):
        self.race, self.book, n = race, book, race.sim.n_cars
        self._inside = np.zeros(n, dtype=bool)
        self._came = np.zeros(n, dtype=int)
        self._through = np.full(n, np.nan)      # s that a car took which only drives through, at the second limit line
        self._last: dict[int, tuple[Stop, float]] = {}     # car: how its stop ended, and when it left the lane

    def after_step(self) -> None:
        race, pits = self.race, self.race.pits
        if pits is None or pits.boxes is None:
            return
        for c in np.flatnonzero(pits.inside & ~self._inside):
            self._came[c], self._through[c] = race.order.position[c], np.nan
            self._last.pop(int(c), None)
        for c in np.flatnonzero(pits.inside | self._inside):
            stop = self._in_lane(int(c)) if pits.inside[c] else None
            if stop is None and c in self._last:
                self._last[int(c)] = self._with_place(self._last[c][0]), race.t
            elif stop is not None:
                self._last[int(c)] = stop, race.t
        self._inside = pits.inside.copy()

    def of(self, c: int) -> Stop | None:
        """None for a car that is not in the lane and did not just leave it."""
        stop, at = self._last.get(int(c), (None, -np.inf))
        return stop if stop and self.race.t - at <= KEPT_S else None

    def _with_place(self, stop: Stop) -> Stop:
        return stop._replace(places=(int(self._came[stop.car]), int(self.race.order.position[stop.car])))

    def _in_lane(self, c: int) -> Stop | None:
        race, pits, boxes = self.race, self.race.pits, self.race.pits.boxes
        now, state = boxes._now[c], race.sim.condition.state
        if "entered" not in now:             # past the second limit line: its record is written
            record = last_record(boxes, c)
            return self._with_place(of_record(record, race.t)) if record else None
        lane = race.t - now["entered"]
        stop = self._with_place(Stop(c, now["lap"], COMING, lane, old=int(state.compound[c]), new=int(pits.calls[c]), age=int(state.tyre_laps[c])))
        if "released" in now:
            return stop._replace(phase=GONE, stand=box_time(race, c), t=now["work"].total, old=now["old"], new=now["new"], age=now["age"],
                                 work=now["work"], released=True)
        if pits._served[c]:
            if pits._d[c] >= pits.lane.limit_end:
                self._through[c] = lane if np.isnan(self._through[c]) else self._through[c]
            return stop._replace(phase=THROUGH, lane=lane if np.isnan(self._through[c]) else float(self._through[c]), new=-1)
        if "stopped" not in now:
            return stop._replace(to_box=max(float(pits.lane.box_d[pits._box(c)] - pits._d[c]), 0.0))
        work, stood = boxes.work[c], float(pits._stand[c])
        left = self._penalty_left(c)
        if left > 0:
            return stop._replace(phase=PENALTY, penalty=left, work=work)
        return stop._replace(phase=HELD if stood > work.total + race.sim.dt else WORKING, stand=stood, t=min(stood, work.total), work=work)

    def _penalty_left(self, c: int) -> float:
        """The clock of the stop stands at its first step while a penalty is served (race/penalties.py)."""
        return 0.0 if self.book is None else float(max(self.book._due[c] - self.book._paid[c], 0.0))
