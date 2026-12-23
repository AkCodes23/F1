"""A season: its calendar, who races, what happened in each round, the standings, and the file that holds it all.

Plain Python on purpose, like points.py and weekend.py. Nothing here runs a race: `sessions.run_weekend` does, and
`Season.record` adds what it returns. A season never changes; `record` gives a new one. Cars are numbered from 0 in the
order of `entries`. Only results are kept, and the standings are worked out from them each time.

The calendar of 2025 (dates are those of the race) and its six sprint weekends (Shanghai, Miami, Spa, Austin, Sao Paulo, Qatar):
  [1] formula1.com/en/latest/article/fia-and-formula-1-announces-calendar-for-2025.48ii9hOMGxuOJnjLgpA5qS
  [2] en.wikipedia.org/wiki/2025_Formula_One_World_Championship (the same order, and the names)
Round 22, Las Vegas on 2025-11-22, is left out while its road waits in track/catalog_v2.py.
A season file keeps its own calendar, so one begun when only sixteen rounds were known goes on with those.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from datetime import date
from pathlib import Path

from f1sim.track.catalog_v2 import CIRCUITS

from .points import RaceResult, Standing, season_rules, standings

VERSION = 1  # of the file
SEASON_FILE = Path("seasons/season.json")  # of the race window, unless it is given another one


def _typed(thing, **kinds) -> None:
    for name, kind in kinds.items():
        if type(getattr(thing, name)) is not kind:
            raise TypeError(f"{name} must be {kind.__name__}, got {getattr(thing, name)!r}")


@dataclass(frozen=True)
class Round:
    number: int       # in the real calendar
    name: str
    track: str        # as in track/catalog_v2.py
    date: str         # of the race, year-month-day
    sprint: bool = False

    def __post_init__(self):
        _typed(self, number=int, name=str, track=str, date=str, sprint=bool)
        date.fromisoformat(self.date)
        if self.track not in CIRCUITS:
            raise ValueError(f"there is no circuit {self.track!r}")


CALENDAR_2025 = (  # [1], [2]
    Round(1, "Australian Grand Prix", "Melbourne", "2025-03-16"),
    Round(2, "Chinese Grand Prix", "Shanghai", "2025-03-23", sprint=True),
    Round(3, "Japanese Grand Prix", "Suzuka", "2025-04-06"),
    Round(4, "Bahrain Grand Prix", "Sakhir", "2025-04-13"),
    Round(5, "Saudi Arabian Grand Prix", "Jeddah", "2025-04-20"),
    Round(6, "Miami Grand Prix", "Miami", "2025-05-04", sprint=True),
    Round(7, "Emilia Romagna Grand Prix", "Imola", "2025-05-18"),
    Round(8, "Monaco Grand Prix", "Monaco", "2025-05-25"),
    Round(9, "Spanish Grand Prix", "Catalunya", "2025-06-01"),
    Round(10, "Canadian Grand Prix", "Montreal", "2025-06-15"),
    Round(11, "Austrian Grand Prix", "Spielberg", "2025-06-29"),
    Round(12, "British Grand Prix", "Silverstone", "2025-07-06"),
    Round(13, "Belgian Grand Prix", "Spa", "2025-07-27", sprint=True),
    Round(14, "Hungarian Grand Prix", "Budapest", "2025-08-03"),
    Round(15, "Dutch Grand Prix", "Zandvoort", "2025-08-31"),
    Round(16, "Italian Grand Prix", "Monza", "2025-09-07"),
    Round(17, "Azerbaijan Grand Prix", "Baku", "2025-09-21"),
    Round(18, "Singapore Grand Prix", "Singapore", "2025-10-05"),
    Round(19, "United States Grand Prix", "Austin", "2025-10-19", sprint=True),
    Round(20, "Mexico City Grand Prix", "MexicoCity", "2025-10-26"),
    Round(21, "Sao Paulo Grand Prix", "SaoPaulo", "2025-11-09", sprint=True),
    Round(23, "Qatar Grand Prix", "Lusail", "2025-11-30", sprint=True),
    Round(24, "Abu Dhabi Grand Prix", "YasMarina", "2025-12-07"),
)


@dataclass(frozen=True)
class Entry:
    """A driver and the team it scores for."""
    name: str
    team: str

    def __post_init__(self):
        _typed(self, name=str, team=str)


@dataclass(frozen=True)
class RoundResult:
    number: int                    # of the Round
    qualifying: tuple[int, ...]    # every car, best first; cars that were not classified at the end
    race: RaceResult
    sprint: RaceResult | None = None

    @property
    def results(self) -> tuple[RaceResult, ...]:
        """In the order they were driven."""
        return (self.race,) if self.sprint is None else (self.sprint, self.race)


@dataclass(frozen=True)
class Season:
    year: int
    laps: int      # of each race, unless a round is run with another number
    seed: int      # for everything left to chance
    entries: tuple[Entry, ...]
    calendar: tuple[Round, ...] = CALENDAR_2025
    rounds: tuple[RoundResult, ...] = ()
    teams: bool = False    # weekends of the eight teams with cars of their own, practice and a real qualifying (team_weekend.py)

    def __post_init__(self):
        _typed(self, year=int, laps=int, seed=int, teams=bool)
        season_rules(self.year)  # raises for a year without rules
        if self.laps < 1 or self.seed < 0:
            raise ValueError("a season needs at least one lap a race, and a seed that is not negative")
        if len(self.entries) < 2 or len({e.name for e in self.entries}) != len(self.entries):
            raise ValueError("a season needs at least two drivers, each with its own name")
        numbers = [r.number for r in self.calendar]
        if not numbers or numbers != sorted(set(numbers)):
            raise ValueError("a season needs rounds, with rising numbers")
        if len(self.rounds) > len(self.calendar):
            raise ValueError("more rounds were driven than the calendar has")
        for planned, done in zip(self.calendar, self.rounds):
            self._check(planned, done)

    @property
    def next_round(self) -> Round | None:
        """None when the season is over."""
        return self.calendar[len(self.rounds)] if len(self.rounds) < len(self.calendar) else None

    @property
    def team_of(self) -> dict[int, str]:
        return {car: entry.team for car, entry in enumerate(self.entries)}

    def record(self, result: RoundResult) -> Season:
        """The season with one more round."""
        if self.next_round is None:
            raise ValueError("the season is over")
        return replace(self, rounds=(*self.rounds, result))

    def drivers(self, after: int | None = None) -> list[Standing]:
        """The table after so many rounds, by default all so far. The name of each line is the number of the car."""
        return self._table(after, None)

    def constructors(self, after: int | None = None) -> list[Standing]:
        return self._table(after, self.team_of)

    def _table(self, after: int | None, team_of: Mapping[int, str] | None) -> list[Standing]:
        after = len(self.rounds) if after is None else after
        if not 0 <= after <= len(self.rounds):
            raise ValueError(f"{len(self.rounds)} rounds were driven, not {after}")
        done = self.rounds[:after]
        return standings([r for d in done for r in d.results], season_rules(self.year), team_of, [d.qualifying for d in done])

    def _check(self, planned: Round, done: RoundResult) -> None:
        cars, where = set(range(len(self.entries))), f"round {planned.number}"
        if done.number != planned.number:
            raise ValueError(f"{where} comes next, not round {done.number}")
        if (done.sprint is not None) != planned.sprint:
            raise ValueError(f"{where} must have a sprint result" if planned.sprint else f"{where} has no sprint")
        if sorted(done.qualifying) != sorted(cars):
            raise ValueError(f"{where}: qualifying must name every car once")
        for result in done.results:
            if not set(result.order) <= cars or result.sprint != (result is done.sprint):
                raise ValueError(f"{where}: a car that is not entered, or a sprint in place of a race")


# ---------------------------------------------------------------- the file

class SeasonFileError(ValueError):
    """The file is not a season that this version can read."""


def save(season: Season, path: Path) -> None:
    """Write the whole file beside the old one and then swap them, so that a crash cannot leave half a season."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"version": VERSION} | asdict(season), indent=1, ensure_ascii=False, default=sorted)  # sorted: for sets
    handle, part = tempfile.mkstemp(prefix=path.name, suffix=".part", dir=path.parent)
    try:
        with open(handle, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(part, path)
    except BaseException:
        Path(part).unlink(missing_ok=True)
        raise


def load(path: Path) -> Season:
    """Read a season and check all of it. Raises SeasonFileError if anything is wrong with its contents."""
    text = Path(path).read_bytes()
    try:
        return _season(json.loads(text.decode("utf-8")))
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        raise SeasonFileError(f"{path} is not a season that can be read: {error}") from error


def _season(data) -> Season:
    if not isinstance(data, dict) or data.get("version") != VERSION:
        raise ValueError(f"it needs version {VERSION}")
    data = {"teams": False} | data          # files from before there were teams do not say so
    data = _known(Season, {k: v for k, v in data.items() if k != "version"})
    return Season(**data | {"entries": tuple(Entry(**_known(Entry, e)) for e in _list(data["entries"])),
                            "calendar": tuple(Round(**_known(Round, r)) for r in _list(data["calendar"])),
                            "rounds": tuple(_round(r) for r in _list(data["rounds"]))})


def _round(data) -> RoundResult:
    data = _known(RoundResult, data)
    sprint = None if data["sprint"] is None else _result(data["sprint"])
    return RoundResult(_whole(data["number"]), _cars(data["qualifying"]), _result(data["race"]), sprint)


def _result(data) -> RaceResult:
    data = _known(RaceResult, data)
    optional = {name: None if data[name] is None else _whole(data[name]) for name in ("green_laps", "fastest_lap")}
    if not isinstance(data["stopped"], bool) or not isinstance(data["sprint"], bool):
        raise TypeError("stopped and sprint must be true or false")
    return RaceResult(**data | optional | {
        "order": _cars(data["order"]), "laps": _cars(data["laps"]), "planned_laps": _whole(data["planned_laps"]),
        "disqualified": frozenset(_cars(data["disqualified"])), "tied": tuple(_cars(g) for g in _list(data["tied"]))})


def _known(kind, data) -> dict:
    """`data` if it has exactly the fields of the class: a missing one must not be filled in without a word."""
    names = {f.name for f in fields(kind)}
    if not isinstance(data, dict) or set(data) != names:
        raise ValueError(f"a {kind.__name__} needs exactly {sorted(names)}")
    return data


def _list(data) -> list:
    if not isinstance(data, list):
        raise TypeError(f"expected a list, got {data!r}")
    return data


def _whole(value) -> int:
    if not isinstance(value, int) or isinstance(value, bool):  # True is an int as well
        raise TypeError(f"expected a whole number, got {value!r}")
    return value


def _cars(data) -> tuple[int, ...]:
    return tuple(_whole(v) for v in _list(data))
