"""The power units of a season: how many parts a driver may use, how they wear, and the grid places that a further one costs.

Opt-in: without a `Parts` nothing in race or season changes. Plain Python, like season.py. `Parts` only keeps what each weekend
did to the engines; which part is new, old or one too many is worked out from that each time, as standings are.

[R] FIA 2025 Formula One Sporting Regulations, issue 5, article 28.2 and 28.3 (fia.com; also tracinginsights.com/fia-docs):
    a season allows 4 engines (ICE), MGU-H, turbochargers and MGU-K, 2 energy stores and control electronics, 8 sets of exhausts;
    the first one too many of a kind costs 10 places on the grid, each further one of that kind 5, at the first race weekend
    in which it is used, and they add up. More than 15 places: behind all classified cars (weekend.form_grid).
    The limit on gearboxes (article 29) was taken out of the 2025 rules in issue 4, so gearboxes neither count nor cost places.
[E] everything about wear: no maker publishes it. Lives are chosen so that a season of 24 ordinary weekends just fits the limits.
    So only a failure, or much harder use than usual, leads to a penalty.
Weekends that a shorter calendar leaves out count as ordinary ones, with a penalty taken there if one
is due. Every Grand Prix wears as a full distance does, however few laps are simulated. Left out: a pool of old parts for Fridays,
parts changed before they are worn out to choose where the penalty falls, and new parts after a crash.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import NamedTuple

VERSION = 1
FIRST_PLACES, NEXT_PLACES = 10, 5        # [R]
RACE_KM, SPRINT_KM = 305.0, 100.0        # [R]
OTHER_KM = 120.0                         # qualifying and the practice that is driven with the race engine [E]
ENGINE = "ICE"


class Kind(NamedTuple):
    allowed: int      # in a season [R]
    life_km: float    # of ordinary use [E]


KINDS: dict[str, Kind] = {ENGINE: Kind(4, 2900.0), "MGU-H": Kind(4, 2900.0), "TC": Kind(4, 2900.0), "MGU-K": Kind(4, 2900.0),
                          "ES": Kind(2, 5800.0), "CE": Kind(2, 5800.0), "EX": Kind(8, 1600.0)}


@dataclass(frozen=True)
class Use:
    """What one simulated weekend did, per car."""
    number: int                     # of the Round
    sprint: bool
    stress: tuple[float, ...]       # wear of the engine against ordinary use, 1 as usual
    failed: tuple[bool, ...]        # the engine broke

    def __post_init__(self):
        if (not isinstance(self.number, int) or isinstance(self.number, bool)
                or not isinstance(self.sprint, bool) or len(self.stress) != len(self.failed)):
            raise ValueError("a weekend needs a number, whether it had a sprint, and the same cars in both lists")
        if not all(isinstance(s, (int, float)) and 0 <= s < 10 for s in self.stress) or not all(isinstance(f, bool) for f in self.failed):
            raise ValueError("stress must be between 0 and 10, and failed true or false")


@dataclass(frozen=True)
class Fitted:
    """The parts of one car, per kind in the order of KINDS."""
    used: tuple[int, ...] = (1,) * len(KINDS)       # so many so far, with the one in the car
    wear: tuple[float, ...] = (0.0,) * len(KINDS)   # of the one in the car: 0 new, 1 at the end of its life

    @property
    def engine_wear(self) -> float:
        return self.wear[list(KINDS).index(ENGINE)]

    def ready(self, km: float) -> Fitted:
        """With a new part of each kind that would not last `km` more of ordinary use."""
        old = [w + km / kind.life_km > 1 for w, kind in zip(self.wear, KINDS.values())]
        return Fitted(tuple(u + o for u, o in zip(self.used, old)), tuple(0.0 if o else w for w, o in zip(self.wear, old)))

    def driven(self, km: float, stress: float = 1.0, failed: bool = False) -> Fitted:
        """Harder use wears what burns and turns, not the electronics. A broken engine is replaced before the next weekend."""
        wear = [w + km / kind.life_km * (1.0 if name in ("ES", "CE") else stress)
                for w, (name, kind) in zip(self.wear, KINDS.items())]
        return Fitted(self.used, tuple(1.0 if failed and name == ENGINE else min(w, 1.0) for w, name in zip(wear, KINDS)))


def places(before: Fitted, now: Fitted) -> int:
    """Grid places that the parts taken between the two cost."""
    total = 0
    for old, new, kind in zip(before.used, now.used, KINDS.values()):
        for count in range(old + 1, new + 1):
            if count > kind.allowed:
                total += FIRST_PLACES if count == kind.allowed + 1 else NEXT_PLACES
    return total


@dataclass(frozen=True)
class Parts:
    cars: int
    weekends: tuple[Use, ...] = ()

    def __post_init__(self):
        numbers = [u.number for u in self.weekends]
        if not isinstance(self.cars, int) or isinstance(self.cars, bool) or self.cars < 1 or numbers != sorted(set(numbers)) or any(n < 1 for n in numbers):
            raise ValueError("parts need at least one car, and weekends with rising numbers")
        if any(len(u.stress) != self.cars for u in self.weekends):
            raise ValueError(f"every weekend needs all {self.cars} cars")

    def record(self, use: Use) -> Parts:
        return replace(self, weekends=(*self.weekends, use))

    def before(self, number: int, sprint: bool = False) -> tuple[tuple[Fitted, ...], dict[int, int]]:
        """What each car has fitted for round `number` of the real calendar, and the grid places it loses there."""
        if self.weekends and number <= self.weekends[-1].number:
            raise ValueError(f"round {number} has been driven")
        cars = [self._one(c, number, sprint) for c in range(self.cars)]
        return tuple(now for now, _ in cars), {c: lost for c, (_, lost) in enumerate(cars) if lost}

    def _one(self, car: int, number: int, sprint: bool) -> tuple[Fitted, int]:
        done, parts = {u.number: u for u in self.weekends}, Fitted()
        for n in range(1, number):
            use = done.get(n)
            km = weekend_km(use is not None and use.sprint)
            parts = parts.ready(km)
            parts = parts.driven(km) if use is None else parts.driven(km, use.stress[car], use.failed[car])
        now = parts.ready(weekend_km(sprint))
        return now, places(parts, now)


def weekend_km(sprint: bool) -> float:
    return RACE_KM + OTHER_KM + (SPRINT_KM if sprint else 0.0)


# ---------------------------------------------------------------- the file beside that of the season

def parts_file(season_file: Path) -> Path:
    return Path(season_file).with_suffix(".parts.json")


def save_parts(parts: Parts, path: Path) -> None:
    """Whole or not at all."""
    part = Path(path).with_suffix(".part")
    part.write_text(json.dumps({"version": VERSION} | asdict(parts), indent=1), encoding="utf-8")
    os.replace(part, path)


def load_parts(path: Path, driven: Sequence[int]) -> Parts:
    """`driven`: numbers of the rounds that the season has. Further ones belong to a weekend that was never saved, and are dropped."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, Mapping) or data.get("version") != VERSION or set(data) != {"version", "cars", "weekends"}:
            raise ValueError(f"it needs version {VERSION}, cars and weekends")
        uses = [Use(**u | {"stress": tuple(u["stress"]), "failed": tuple(u["failed"])}) for u in data["weekends"]]
        parts = Parts(data["cars"], tuple(uses[: len(driven)]))
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"{path} does not hold the parts of a season: {error}") from error
    if [u.number for u in parts.weekends] != list(driven):
        raise ValueError(f"{path} does not belong to this season: its rounds differ")
    return parts
