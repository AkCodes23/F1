"""What the pit wall tells each driver: one short line at a time, from what really happens in the race. No graphics here."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .control import GREEN, RESTART, SAFETY_CAR, SC_ENDING, VSC, VSC_ENDING
from .pit_crew import LONGEST_CLEAN_S, WHEELS
from .red_flag import FORMATION, RED
from .slow_stops import STUCK_S

SHOWN_S = 5.0          # how long a line stays up [E]
EVERY_S = 0.25         # how often the pit wall looks
NEAR_S = 1.0           # the car behind that is worth a word: within a second it may use its DRS [R]
AGAIN_S = 40.0         # the same kind of line is not said again sooner [E]
TYRES = ("softs", "mediums", "hards", "intermediates", "wets")
CONTROL = {RED: "Red flag. Slow down and come back to the grid", SAFETY_CAR: "Safety car is out. No passing",
           SC_ENDING: "Safety car comes in this lap", VSC: "Virtual safety car. Keep your speed down",
           VSC_ENDING: "Virtual safety car is ending", RESTART: "Race on at the line. No passing before it",
           FORMATION: "Formation lap. Tyres and brakes up to temperature"}


class Line(NamedTuple):
    time: float
    kind: str
    text: str


class Radio:
    """`line(c)`: what car `c` hears now, "" for nothing. `said`: everything each car has heard."""

    def __init__(self, drivers):
        race = drivers.race
        self._drivers, self.said = drivers, [[] for _ in range(race.sim.n_cars)]
        self._was: list[set[str]] = [set() for _ in self.said]
        self._last: list[dict[str, float]] = [{} for _ in self.said]
        self._log_at, self._due = len(drivers.control.log), -np.inf

    def line(self, c: int) -> str:
        lines = self.said[c]
        return lines[-1].text if lines and 0 <= self._drivers.race.t - lines[-1].time < SHOWN_S else ""

    def update(self) -> None:
        race = self._drivers.race
        if race.t < self._due:
            return
        self._due = race.t + EVERY_S
        penalties = self._new_penalties()
        chased = self._chased()
        for c in np.flatnonzero(race.running & np.isnan(race.finish_time)):
            now = penalties.get(int(c), {}) | self._true_now(c, chased)  # a penalty is news only once
            for kind, text in now.items():      # the most important first
                fresh = kind not in self._was[c] and race.t - self._last[c].get(kind, -np.inf) > AGAIN_S
                if fresh and not (self.line(c) and kind in MINOR):
                    self.said[c].append(Line(race.t, kind, text))
                    self._last[c][kind] = race.t
                    break
            heard = {line.kind for line in self.said[c][-1:]}
            self._was[c] = {kind for kind in now if kind in self._was[c] or kind in heard}

    def _new_penalties(self) -> dict[int, dict[str, str]]:
        log = self._drivers.control.log
        new, self._log_at = log[self._log_at:], len(log)
        return {entry.car: {f"penalty {entry.time}": f"{entry.penalty} penalty: {entry.reason}" if entry.penalty
                            else f"Careful: {entry.reason}"} for entry in new}

    def _at_the_box(self, c: int) -> dict[str, str]:
        """Why the stop takes longer than usual, if it does."""
        pits = self._drivers.race.pits
        if pits is None or not pits.inside[c] or pits._served[c] or pits._stand[c] <= 0:
            return {}
        work = pits.boxes.work[c] if pits.boxes else None
        if work is None:
            return {"slow stop": "Slow stop, wait for the wheel"} if pits._stand[c] > STUCK_S else {}
        if pits._stand[c] > work.total:
            return {"traffic": "Hold, traffic"}
        if work.fault and pits._stand[c] > LONGEST_CLEAN_S:
            where = f", {WHEELS[work.corner]}" if work.corner >= 0 else ""
            return {"slow stop": f"{work.fault.capitalize()}{where}"}
        return {"nose": "Wait, new front wing"} if work.nose else {}

    def _chased(self) -> np.ndarray:
        """Cars with the next one in the order less than a second behind."""
        order = self._drivers.race.order
        near = (order.position > 1) & (order.gap_ahead_s < NEAR_S)
        return np.isin(order.position, order.position[near] - 1) & (order.position > 0)

    def _true_now(self, c: int, chased: np.ndarray) -> dict[str, str]:
        """Every line that fits the car at this moment, by kind."""
        drivers, race, control, pits = self._drivers, self._drivers.race, self._drivers.control, self._drivers.race.pits
        lines = {}
        if control.state != GREEN:
            lines[f"control {control.state}"] = CONTROL[control.state]
        if race.trouble.flat[c]:
            lines["flat"] = "You have a flat tyre. Come in"
        if pits is not None and pits.calls[c] >= 0 and not pits.inside[c]:
            lines["box"] = f"Box this lap for {TYRES[int(pits.calls[c])]}"
        lines |= self._at_the_box(c)
        if drivers.orders and drivers.orders.asked[c]:
            lines["let by"] = "Let your team mate by"
        if drivers.orders and drivers.orders.mate[c] >= 0 and drivers.orders.asked[drivers.orders.mate[c]]:
            lines["mate"] = "Your team mate will let you by"
        if control.blue[c]:
            lines["blue"] = "Blue flag. Let the car behind by"
        if control.flags[control.sector[c]] and control.state == GREEN:
            lines["yellow"] = "Yellow flag. Slow down"
        if drivers._sky is not None and drivers._sky.weather.rain > 0:
            lines["rain"] = "It is raining"
        if race.laps > 1 and race.laps_done[c] == race.laps - 1:
            lines["last lap"] = "Last lap"
        if chased[c] and control.state == GREEN and race.laps_done[c] > 0:
            lines["behind"] = "Car behind within a second"
        return lines


MINOR = {"behind", "rain", "last lap"}    # these wait until the line before has gone
