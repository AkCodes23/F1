"""A race weekend: qualifying, parc ferme, the starting grid and the points.

Plain Python on purpose, like points.py, where the sources [1]-[8] are listed. The simulator, a replay or a test
drives it with events; nothing here knows how a car moves. Times are seconds on one clock that never runs back.
Set-ups are plain mappings from a name to a value.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from .points import QualifyingFormat, RaceResult, race_points, season_rules

SLOWEST_SHARE = 1.07        # of the fastest first-segment lap: slower cars are not classified [R] 2 (39.4), 5 (B2.4.3)
MOST_PLACES = 15            # more penalty places than this: behind every classified car [R] 2 (42.3), 5 (B2.5.4)
IN_GARAGE, OUT, FLYING = 0, 1, 2  # how far a car got without a time; decides the order of cars that have none

# What may change in parc ferme. The rules list work, not parameters: the names are ours [E], for the integrator to map.
PERMITTED = frozenset({
    "front_wing",                               # adjusted with the parts on the car [R] 2 (40.2 b), 5 (2.1)
    "compound", "tyre_set", "tyre_temp", "tyre_pressure",  # [R] 2 (40.2 i), 5 (9.1, 9.2)
    "fuel", "charge",                           # fuel and battery [R] 2 (40.2 e, f), 5 (6.1, 5.3)
    "brake_temp",                               # a state at the start, not a set-up [E]
    "brake_bias", "engine_mode", "ers_mode",    # changed from the cockpit, so taken as not frozen [E]
    "mirrors", "seat_belts", "pedals",          # driver comfort [R] 2 (40.2 d), 5 (4.1)
})
CLIMATE = frozenset({"brake_ducts", "cooling"})  # only after "change in climatic conditions" [R] 2 (40.2 c), 5 (3)


class Classification(NamedTuple):
    classified: tuple[int, ...]
    unclassified: tuple[int, ...]  # start behind all others, and only if the stewards let them


class StartingGrid(NamedTuple):
    slots: tuple[int | None, ...]  # car on each slot, pole first; None is a slot left empty by a pit-lane start
    pit_lane: tuple[int, ...]      # cars at the end of the pit lane, in the order they leave it


# ---------------------------------------------------------------- qualifying

@dataclass
class _Segment:
    cars: tuple[int, ...]   # in the order of the segment before
    start: float
    end: float
    open_from: float        # laps begun before this do not count: the start, or the last restart
    laps: dict[int, list[tuple[float, float]]] = field(default_factory=dict)  # car: (lap time, when set)
    effort: dict[int, int] = field(default_factory=dict)

    def best(self, car: int) -> tuple[float, float] | None:
        """(lap time, when set), so that of two equal laps the earlier one is better [R] 2, 5."""
        return min(self.laps.get(car, ()), default=None)

    def ranking(self) -> list[int]:
        """By time; cars without one by how far they got, then by the segment before [R] 2, 5 (B2.4.3 a v)."""
        before = {car: i for i, car in enumerate(self.cars)}

        def key(car: int) -> tuple:
            best = self.best(car)
            return (0, *best) if best else (1, -self.effort.get(car, IN_GARAGE), before[car])
        return sorted(self.cars, key=key)


class Qualifying:
    """The three segments. Feed it events in order of time, then `finish` and ask for the `classification`.

    A lap belongs to the segment it was begun in: one begun before the flag counts, however late it ends.
    That is why a segment is closed only when the next one starts, after the break.
    `cars` are all that were entered, `practice` is the order of the last practice session.
    """

    def __init__(self, cars: Iterable[int], fmt: QualifyingFormat = QualifyingFormat(), start: float = 0.0,
                 practice: Sequence[int] = (), wet: bool = False):
        cars = tuple(cars)
        if not cars or len(set(cars)) != len(cars) or not set(practice) <= set(cars):
            raise ValueError("qualifying needs each car once, and practice only cars that were entered")
        self.cars = tuple(practice) + tuple(c for c in cars if c not in set(practice))
        self.format, self.wet, self.time, self.finished = fmt, wet, start, False
        self._stopped_at: float | None = None
        self._disqualified, self._segments = set(), []
        self._open(self.cars, start)

    @property
    def segment(self) -> str:
        return self.format.names[len(self._segments) - 1]

    @property
    def running(self) -> tuple[int, ...]:
        """Cars still allowed on the track."""
        return () if self.finished else tuple(c for c in self._now.cars if c not in self._disqualified)

    @property
    def remaining(self) -> float:
        """Seconds until the flag; stands still under a red flag."""
        return max(0.0, self._now.end - (self.time if self._stopped_at is None else self._stopped_at))

    @property
    def been_out(self) -> set[int]:
        """Cars that have left the pit lane in any segment."""
        return {car for segment in self._segments for car in segment.effort}

    @property
    def first_segment_over(self) -> bool:
        return self.finished or len(self._segments) > 1 or self.remaining == 0.0

    def advance(self, time: float) -> None:
        """Move the clock. Starts the next segment when its break is over."""
        if self.finished:
            raise ValueError("qualifying is over")
        if not time >= self.time:
            raise ValueError(f"time runs back from {self.time} to {time}")
        self.time = time
        while self._stopped_at is None and len(self._segments) < len(self.format.names):
            again = self._now.end + 60.0 * self.format.breaks[len(self._segments) - 1]
            if time < again:
                break
            out = self.format.eliminated(len(self.cars))[len(self._segments) - 1]
            ranking = self._now.ranking()
            self._open(tuple(ranking[:len(ranking) - out]), again)

    def left_pits(self, time: float, car: int) -> None:
        self._tried(time, car, OUT)

    def began_lap(self, time: float, car: int) -> None:
        """A flying lap begun. Only matters for a car that never completes one."""
        self._tried(time, car, FLYING)

    def lap(self, time: float, car: int, lap_time: float, valid: bool = True) -> bool:
        """A flying lap that ended at `time`. False if it does not count."""
        self._enter(time, car)
        if not (math.isfinite(lap_time) and lap_time > 0):
            raise ValueError(f"not a lap time: {lap_time}")
        now, begun = self._now, time - lap_time
        if car not in self.running or not now.start <= begun < now.end:
            return False
        now.effort[car] = FLYING
        if not valid or self._stopped_at is not None or begun < now.open_from:
            return False
        now.laps.setdefault(car, []).append((lap_time, time))
        return True

    def delete_lap(self, car: int, time: float) -> None:
        """Take away the lap that ended at `time`, for track limits or a yellow flag. Only until the next segment."""
        laps = self._now.laps.get(car, [])
        kept = [lap for lap in laps if lap[1] != time]
        if self.finished or len(kept) == len(laps):
            raise ValueError(f"car {car} has no lap that ended at {time} in this segment")
        self._now.laps[car] = kept

    def red_flag(self, time: float) -> None:
        self.advance(time)
        if self._stopped_at is not None:
            raise ValueError("the session is already stopped")
        self._stopped_at = time

    def resume(self, time: float, again: bool = True) -> None:
        """Go on with the track time that was left. `again=False`: too little for a lap [R] 5 (B4.3.1)."""
        if self._stopped_at is None:
            raise ValueError("the session is not stopped")
        self.advance(time)
        now = self._now
        # Stopped after the flag, only laps in progress are lost and the break starts anew
        now.end = now.end + time - self._stopped_at if again and self._stopped_at < now.end else time
        now.open_from, self._stopped_at = time, None

    def disqualify(self, car: int) -> None:
        if car not in self.cars:
            raise ValueError(f"car {car} is not entered")
        self._disqualified.add(car)

    def finish(self) -> None:
        """Close the session. Called before the last segment, the cars keep the order they had reached."""
        self.finished = True

    def classification(self) -> Classification:
        if not self.finished:
            raise ValueError("qualifying is still running")
        order: list[int] = []
        for segment in reversed(self._segments):
            order += [c for c in segment.ranking() if c not in order]
        slow = [c for c in self.cars if self._too_slow(c) and c not in self._disqualified]
        last = [c for c in self.cars if c in self._disqualified]
        return Classification(tuple(c for c in order if c not in slow + last), tuple(slow + last))

    @property
    def _now(self) -> _Segment:
        return self._segments[-1]

    def _open(self, cars: tuple[int, ...], start: float) -> None:
        end = start + 60.0 * self.format.minutes[len(self._segments)]
        self._segments.append(_Segment(cars, start, end, start))

    def _enter(self, time: float, car: int) -> None:
        if car not in self.cars:
            raise ValueError(f"car {car} is not entered")
        self.advance(time)

    def _tried(self, time: float, car: int, effort: int) -> None:
        self._enter(time, car)
        if car in self.running and time < self._now.end:
            self._now.effort[car] = max(effort, self._now.effort.get(car, IN_GARAGE))

    def _too_slow(self, car: int) -> bool:
        """Out in the first segment with no time, or over 107% on a dry track."""
        first = self._segments[0]
        if len(self._segments) > 1 and car in self._segments[1].cars:
            return False
        best, times = first.best(car), [first.best(c)[0] for c in self.cars if first.best(c)]
        return best is None or not self.wet and best[0] > SLOWEST_SHARE * min(times)


# ---------------------------------------------------------------- grid

def form_grid(result: Classification, penalties: Mapping[int, int] | None = None, back: Iterable[int] = (),
              pit_lane: Iterable[int] = (), withdrawn: Iterable[int] = (), refused: Iterable[int] = ()) -> StartingGrid:
    """The grid after penalties, by the steps of [R] 2 (42.3) and 5 (B2.5.4 b). Used for 2022 and 2023 too [E].

    `penalties`: places per car, already added up. `back`: sent to the back (2022-2025 wording). `withdrawn` in
    time: the grid closes up. `refused`: unclassified cars the stewards do not let start.
    A pit-lane starter leaves its slot empty here; that the real grid does the same is not confirmed [E].
    """
    penalties, back, pit_lane = dict(penalties or {}), set(back), set(pit_lane)
    classified, gone = result.classified, set(withdrawn) | set(refused)
    unknown = (set(penalties) | back | pit_lane | gone) - set(classified + result.unclassified)
    if unknown or set(refused) & set(classified) or any(p < 0 for p in penalties.values()):
        raise ValueError(f"unknown cars {unknown}, a classified car refused, or a negative penalty")
    behind = [c for c in classified if c in back or penalties.get(c, 0) > MOST_PLACES]
    moved = {c: i + penalties[c] for i, c in enumerate(classified, 1) if penalties.get(c, 0) and c not in behind}
    slots: dict[int, int] = {}
    above = math.inf
    # From the last one up: whoever shares a slot with a slower car goes directly ahead of it
    for car in sorted(moved, key=lambda c: (moved[c], classified.index(c)), reverse=True):
        above = min(moved[car], above - 1)
        slots[above] = car
    free = (i for i in range(1, 2 * len(classified) + MOST_PLACES + 1) if i not in slots)
    slots = slots | {next(free): c for c in classified if c not in moved and c not in behind}
    order = [c for c in [slots[i] for i in sorted(slots)] + behind + list(result.unclassified) if c not in gone]
    return StartingGrid(tuple(None if c in pit_lane else c for c in order), tuple(c for c in order if c in pit_lane))


# ---------------------------------------------------------------- parc ferme

class ParcFermeBreach(ValueError):
    """A forbidden set-up change, raised only in strict use."""


class ParcFerme:
    """Holds set-ups from the moment a car enters. Reports forbidden changes; with `strict` it refuses them."""

    def __init__(self, permitted: Iterable[str] = PERMITTED, strict: bool = False):
        self.permitted, self.strict = frozenset(permitted), strict
        self._held: dict[int, dict[str, object]] = {}

    def __contains__(self, car: int) -> bool:
        return car in self._held

    def enter(self, car: int, setup: Mapping[str, object]) -> None:
        """The first entry counts; later ones change nothing."""
        self._held.setdefault(car, dict(setup))

    def release(self) -> None:
        self._held = {}

    def climate_change(self) -> None:
        """The FIA message that allows other brake ducts and cooling."""
        self.permitted |= CLIMATE

    def change(self, car: int, setup: Mapping[str, object]) -> frozenset[str]:
        """Fit this whole set-up. Returns the names that were not allowed to change, also if added or left out."""
        old, missing = self._held[car], object()
        changed = {n for n in old.keys() | setup.keys() if old.get(n, missing) != setup.get(n, missing)}
        forbidden = frozenset(changed - self.permitted)
        if forbidden and self.strict:
            raise ParcFermeBreach(f"car {car}: {sorted(forbidden)} may not change in parc ferme")
        self._held[car] = dict(setup)
        return forbidden


class Weekend:
    """Runs the sessions of one weekend in order and keeps what each needs from the one before.

    `team_of` maps each car entered to its team. With `sprint_laps` it is a sprint weekend.
    """

    def __init__(self, season: int, team_of: Mapping[int, Hashable], laps: int, sprint_laps: int | None = None,
                 strict: bool = False, permitted: Iterable[str] = PERMITTED):
        self.rules, self.team_of = season_rules(season), dict(team_of)
        self.sessions = self.rules.sprint_weekend if sprint_laps else ("qualifying", "race")
        self.laps = {"race": laps, "sprint": sprint_laps}
        self.parc_ferme = ParcFerme(permitted, strict)
        self.setups: dict[int, dict[str, object]] = {c: {} for c in self.team_of}
        self.qualifying: dict[str, Qualifying] = {}
        self.results: dict[str, RaceResult] = {}
        self.pit_lane: dict[str, set[int]] = {"sprint": set(), "race": set()}
        self._cancelled: set[str] = set()

    @property
    def next_session(self) -> str | None:
        """The session that is running or comes next."""
        done = self._cancelled | set(self.results) | {n for n, q in self.qualifying.items() if q.finished}
        return next((n for n in self.sessions if n not in done), None)

    def start_qualifying(self, start: float = 0.0, practice: Sequence[int] = (), wet: bool = False,
                         fmt: QualifyingFormat | None = None) -> Qualifying:
        """Begin the next session, which must be a qualifying one. Feed the laps to what this returns."""
        name = self.next_session
        if name not in ("qualifying", "sprint_qualifying") or name in self.qualifying:
            raise ValueError(f"no qualifying can start now; the session is {name}")
        fmt = fmt or (self.rules.sprint_qualifying if name == "sprint_qualifying" else self.rules.qualifying)
        self.qualifying[name] = Qualifying(self.team_of, fmt, start, practice, wet)
        return self.qualifying[name]

    def cancel_qualifying(self) -> None:
        """Skip a qualifying session that cannot be held. The grid then needs an `order`."""
        if self.next_session not in ("qualifying", "sprint_qualifying") or self.next_session in self.qualifying:
            raise ValueError(f"no qualifying to cancel; the session is {self.next_session}")
        self._cancelled.add(self.next_session)

    def set_up(self, car: int, setup: Mapping[str, object]) -> frozenset[str]:
        """Give a car this whole set-up. Returns the forbidden changes; any of them means a pit-lane start.

        Parc ferme begins when a car first leaves the pit lane in qualifying, or at the end of the first segment
        if it never does [R] 2 (40.2), 5 (B3.5.1). So report each exit (`Qualifying.left_pits`) and move the clock
        (`advance`) before this.
        """
        self._lock()
        forbidden = self.parc_ferme.change(car, setup) if car in self.parc_ferme else frozenset()
        self.setups[car] = dict(setup)
        for name in self._punished() if forbidden else ():
            self.pit_lane[name].add(car)
        return forbidden

    def grid(self, name: str = "race", order: Sequence[int] | None = None, **changes) -> StartingGrid:
        """The grid of the race or sprint. `changes` are those of `form_grid`. `order` replaces a qualifying that
        could not be held: the championship order from 2025 [N], the stewards' choice before."""
        self._check_race(name)
        pit_lane = self.pit_lane[name] | set(changes.pop("pit_lane", ()))
        return form_grid(self._before(name) if order is None else Classification(tuple(order), ()),
                         pit_lane=pit_lane, **changes)

    def finish(self, name: str, order: Sequence[int], laps: Mapping[int, int] | Sequence[int],
               **details) -> dict[int, float]:
        """Store a race or sprint and return its points. `laps[car]` is what the car completed when it took the
        flag or stopped; `details` are the other fields of RaceResult, for example `fastest_lap`."""
        self._check_race(name)
        if name != self.next_session:
            raise ValueError(f"the next session is {self.next_session}, not {name}")
        order = tuple(int(c) for c in order)
        if not set(order) <= set(self.team_of):
            raise ValueError("a car in the result is not entered")
        details = {"planned_laps": self.laps[name]} | details
        self.results[name] = RaceResult(order, tuple(int(laps[c]) for c in order), sprint=name == "sprint", **details)
        if "qualifying" not in self.qualifying or name == "race":
            self.parc_ferme.release()  # after a sprint only where the main qualifying is still to come
        return race_points(self.results[name], self.rules)

    def points(self) -> dict[int, float]:
        """Points of the whole weekend per car. For the season, pass `results` to `points.standings`."""
        scored = [race_points(r, self.rules) for r in self.results.values()]
        return {c: total for c in self.team_of if (total := sum(s.get(c, 0.0) for s in scored)) > 0}

    def _check_race(self, name: str) -> None:
        if name not in ("race", "sprint") or name not in self.sessions:
            raise ValueError(f"no {name!r} to race on this weekend")

    def _before(self, name: str) -> Classification:
        """The session that decides this grid."""
        if name == "race" and "sprint" in self.sessions and self.rules.sprint_sets_grid:
            if "sprint" not in self.results:
                raise ValueError("the sprint sets this grid and has not been run")
            sprint = self.results["sprint"]
            ranked = sprint.ranked + tuple(c for c in sprint.order if c in sprint.disqualified)
            missing = [c for q in self.qualifying["qualifying"].classification() for c in q if c not in ranked]
            return Classification(sprint.classified,
                                  tuple(c for c in ranked if c not in sprint.classified) + tuple(missing))
        source = "sprint_qualifying" if name == "sprint" and not self.rules.sprint_sets_grid else "qualifying"
        if source not in self.qualifying:
            raise ValueError(f"{source} has not been run: pass an order")
        return self.qualifying[source].classification()

    def _lock(self) -> None:
        """Bring the cars into parc ferme that belong there by now. Set-ups only change after this, so late is fine."""
        held = self.qualifying.get("qualifying")
        if held is None and "sprint" not in self.results:
            held = self.qualifying.get("sprint_qualifying")
        if held is None or "race" in self.results:
            return
        for car in self.team_of if held.first_segment_over else held.been_out:
            self.parc_ferme.enter(car, self.setups[car])

    def _punished(self) -> tuple[str, ...]:
        """Which starts a breach now costs."""
        if "sprint" in self.sessions and "sprint" not in self.results:
            return self.rules.breach_before_sprint
        return ("race",)
