"""The race window as a season (--season FILE): qualifying is worked out, the Grand Prix is what you see, and its result goes into
the season's file. The rules, the points and the file are those of race/season.py and f1sim.season, so both programs can go on with
the same file.

R during a race starts that race again; R after the flag goes to the next round, whose qualifying (and sprint) is worked out by a
second thread while the window stays alive.
"""
from __future__ import annotations

import atexit
import ctypes
import threading
from collections.abc import Callable
from pathlib import Path

from f1sim.race.field import Entrant
from f1sim.race.season import Season, load, save
from f1sim.race.sessions import FULL_FIELD, RACE_LAP_S, RACE_SPARE_S, YEAR, finish, grand_prix_start, new_entries, new_weekend, result_of, run_sessions
from f1sim.season import fit_parts, keep_round, open_real

from .grand_prix import RaceSession
from .session import KeyboardControl


def open_season(path: Path, laps: int, cars: int | None, seed: int = 0) -> Season:
    """The season in this file; a new one of rule-based drivers, two to a team, where there is none yet."""
    if path.exists():
        return load(path)
    if cars is not None and not 2 <= cars <= FULL_FIELD:
        raise ValueError(f"a season has 2 to {FULL_FIELD} cars")
    season = Season(YEAR, laps, seed, new_entries(cars or FULL_FIELD))
    save(season, path)
    return season


class Weekend(threading.Thread):
    """Everything of the next round up to the start of the Grand Prix. `said`: what is going on; `error`: why it failed."""

    def __init__(self, path: Path, open_simulator: Callable = open_real, say: Callable[[str], None] = lambda text: None):
        super().__init__(daemon=True)
        self.path, self.season = path, load(path)
        self.event = self.season.next_round
        if self.event is None:
            raise ValueError("the season is over")
        atexit.register(self.stop)
        self._open_simulator, self._tell = open_simulator, say
        self.said, self.error = "", ""

    def _say(self, text: str) -> None:
        self.said = text
        self._tell(text)

    def run(self) -> None:
        try:
            self._work()
        except Exception as error:  # noqa: BLE001  a thread that ends without a word would leave the window waiting for ever
            self.error = f"{type(error).__name__}: {error}"

    def stop(self) -> None:
        """Give up at the next line of Python. A thread that still computes while Python shuts down would crash it."""
        if self.is_alive():
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(self.ident), ctypes.py_object(SystemExit))
            self.join(10.0)

    def _work(self) -> None:
        season, event = self.season, self.event
        self._say(f"{event.name}: getting ready")
        self.simulator = self._open_simulator(season)
        self.parts, lost = fit_parts(self.path, season, self.simulator, event)
        self.weekend = new_weekend(event, season.team_of, season.laps, season.year)
        run_sessions(self.simulator, self.weekend, event, season.seed, self._say, lost, until="race")
        self.order, self.chance = grand_prix_start(self.weekend, event, season.seed, lost)

    def keep(self, race, control) -> Season:
        """Write the result of the Grand Prix to the season's file. Returns the season with it."""
        finish(self.weekend, "race", self.simulator.outcome(race, control))
        return keep_round(self.path, self.season, result_of(self.weekend, self.event), self.simulator, self.parts)


class SeasonRace(RaceSession):
    """`season`: as in the file. `kept`: the race on screen is in it."""

    def __init__(self, path: Path, log: Path | None = None, open_simulator: Callable = open_real, say: Callable[[str], None] = print):
        self.path, self._open_simulator = Path(path), open_simulator
        self.now, self.coming, self.kept, self.trouble = self._prepared(say), None, False, ""
        self.season = self.now.season
        field = tuple(getattr(self.now.simulator, "field", None) or (Entrant(entry.name) for entry in self.season.entries))
        super().__init__(self.now.event.track, laps=self.season.laps, seed=self.season.seed, log=log, car=self.now.simulator.car, field=field)

    def _prepared(self, say) -> Weekend:
        weekend = Weekend(self.path, self._open_simulator, say)
        weekend.run()       # here, not beside: there is no window yet
        if weekend.error:
            raise ValueError(weekend.error)
        return weekend

    def _start(self, track, n_cars, car, policies) -> tuple:
        return self.now.simulator._open(track, self.now.order, self.laps, self.now.chance)

    @property
    def title(self) -> str:
        return f"Round {self.now.event.number} of {self.season.calendar[-1].number}: "

    def step(self, keys=frozenset(), axes=None) -> None:
        super().step(keys, axes)
        if not self.kept and (self.race.finished or self.race.t > RACE_LAP_S * self.laps + RACE_SPARE_S):
            self._keep()
        if self.coming is not None and not self.coming.is_alive():
            self._arrive()

    def _keep(self) -> None:
        self.kept = True
        try:
            self.season = self.now.keep(self.race, self.control)
        except (OSError, ValueError) as error:
            self.trouble = f"NOT SAVED: {error}"

    def restart(self) -> None:
        """This race again until the flag; then the next round."""
        if self.coming is not None or self.season.next_round is None:
            return
        if self.kept:
            self.coming = Weekend(self.path, self._open_simulator)
            self.coming.start()
        elif self.race.t > self._opened_at:
            self.telemetry.close()
            self._new_log(f"{self.now.event.track}_again")
            self._open(self.now.event.track, self.sim.n_cars, self._car, self._names)
            self._empty_hands()

    def _arrive(self) -> None:
        coming, self.coming = self.coming, None
        if coming.error:
            self.trouble = coming.error
            return
        self.telemetry.close()
        self.now, self.season, self.kept, self.trouble = coming, coming.season, False, ""
        self._new_log(coming.event.track)
        self._open(coming.event.track, self.sim.n_cars, self._car, self._names)
        self._empty_hands()

    def _empty_hands(self) -> None:
        """A new race: whoever drove keeps the same car."""
        me, self.player = self.player, None
        if me is not None:
            self.take_over(me)
        else:
            self.keys = KeyboardControl()

    @property
    def outlook(self) -> str:
        """What comes next, for the season's panel."""
        return self.message() + ("  (the first time at a circuit this takes minutes)" if self.coming is not None else "")

    def message(self) -> str:
        if self.trouble:
            return self.trouble
        if self.coming is not None:
            return self.coming.said
        if self.kept:
            return "The season is over" if self.season.next_round is None else f"Saved. R: on to the {self.season.next_round.name}"
        return super().message()
