"""Championship rules per season: points, shortened races, standings, and the timetable of qualifying.

Plain Python on purpose (no NumPy, no simulator), so that results can also come from a replay or a test.

Where the rules come from ([R] = read in the FIA text, [N] = only from news or Wikipedia, [E] = our choice)
  [1] 2022 Sporting Regulations issue 7, articles 6.4-6.6, 7
      fia.com/sites/default/files/fia_2022_formula_1_sporting_regulations_-_issue_7_-_2022-06-29.pdf
  [2] 2024 Sporting Regulations issue 4, articles 6.4-6.6, 7, 39, 40, 42, 62
      fia.com/sites/default/files/fia_2024_formula_1_sporting_regulations_-_issue_4_-_2024-02-13.pdf
  [3] 2025 Sporting Regulations issue 1, articles 6-7 (an early issue: it still has the fastest-lap point)
      fia.com/sites/default/files/fia_2025_formula_1_sporting_regulations_-_issue_1_-_2024-07-31.pdf
  [4] 2026 Regulations section A issue 2, articles A2.1.4 and A2.2
      fia.com/system/files/documents/fia_2026_f1_regulations_-_section_a_general_provisions_-_iss_02_-_2026-02-27.pdf
  [5] 2026 Regulations section B issue 7, articles B2-B4 and appendix B2
      api.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_b_sporting_-_iss_07_-_2026-06-25.pdf
  [6] No fastest-lap point from 2025 [N]: formula1.com "Fastest lap point to be scrapped in 2025 after
      latest FIA World Motor Sport Council meeting"
  [7] 2023 change to shortened races [N]: timeslive.co.za "F1 rewrites the rule on shortened races"
  [8] Sprint timetable and two parc ferme periods from 2024 [N]: skysports.com "F1 Sprint format: How new
      2024 schedule will work"
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

RACE = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)   # [R] 1-4
SPRINT = (8, 7, 6, 5, 4, 3, 2, 1)            # [R] 1-4
# Share of the planned distance (percent) the leader must have completed, and the points from there on. [R] 1-4
BANDS = (
    (75, RACE),
    (50, (19, 14, 12, 10, 8, 6, 4, 3, 2, 1)),
    (25, (13, 10, 8, 6, 5, 4, 3, 2, 1)),
    (0, (6, 4, 3, 2, 1)),
)
SPRINT_SHARE = 50          # percent; below it a sprint gives nothing [R] 1-4
FASTEST_LAP_SHARE = 50     # percent; below it there is no fastest-lap point [R] 1, 2
FASTEST_LAP_PLACES = 10    # the fastest lap counts only for a car in the top ten [R] 1, 2
MIN_GREEN_LAPS = 2         # laps of the leader without safety car [R] 1-4

# When the reduced scale is looked at: only after a red flag that ended the race, whenever it was shorter, or always
STOPPED, SHORTER, ALWAYS = "stopped", "shorter", "always"


@dataclass(frozen=True)
class QualifyingFormat:
    """Three timed segments. `minutes` of track time, and the break after each of the first two."""
    names: tuple[str, ...] = ("Q1", "Q2", "Q3")
    minutes: tuple[float, ...] = (18.0, 15.0, 12.0)
    breaks: tuple[float, ...] = (7.0, 8.0)
    final_cars: int = 10

    def __post_init__(self):
        if not len(self.names) == len(self.minutes) == len(self.breaks) + 1 == 3:
            raise ValueError("a qualifying format has three segments and two breaks")
        if min(self.minutes) <= 0 or min(self.breaks) < 0 or self.final_cars < 1:
            raise ValueError("segments need time and at least one car in the last one")

    def eliminated(self, cars: int) -> tuple[int, int]:
        """Cars out after the first and second segment: 5 of 20, 6 of 22, 7 of 24 [R] 2, 5.

        An odd field loses one more in the first segment, and up to `final_cars` nobody is eliminated [E].
        Pass every car that was entered: one that stays in the garage is one of those eliminated.
        """
        surplus = max(0, cars - self.final_cars)
        return surplus - surplus // 2, surplus // 2

    def scaled(self, share: float) -> QualifyingFormat:
        """Shorter segments for a quick session. Breaks stay, as laps begun before the flag end in them."""
        return replace(self, minutes=tuple(m * share for m in self.minutes))


SPRINT_QUALIFYING = QualifyingFormat(("SQ1", "SQ2", "SQ3"), (12.0, 10.0, 8.0), (7.0, 7.0))  # [R] 2, 5


@dataclass(frozen=True)
class SeasonRules:
    season: int
    reduced_when: str = SHORTER
    fastest_lap: int = 1
    tie_by_qualifying: bool = False           # 2026: the last tie-break. Before it the FIA picks a winner
    qualifying: QualifyingFormat = QualifyingFormat()
    sprint_qualifying: QualifyingFormat = SPRINT_QUALIFYING
    sprint_weekend: tuple[str, ...] = ("sprint_qualifying", "sprint", "qualifying", "race")
    breach_before_sprint: tuple[str, ...] = ("sprint",)  # started from the pit lane after a parc ferme breach

    def __post_init__(self):
        if self.reduced_when not in (STOPPED, SHORTER, ALWAYS):
            raise ValueError(f"unknown rule for shortened races: {self.reduced_when!r}")

    @property
    def sprint_sets_grid(self) -> bool:
        """In 2022 the sprint was the last part of qualifying."""
        return "sprint_qualifying" not in self.sprint_weekend


_SEASONS = {r.season: r for r in (
    # Reduced points only if the race "is suspended ... and cannot be resumed" [R] 1: full points at Suzuka 2022
    SeasonRules(2022, STOPPED, sprint_weekend=("qualifying", "sprint", "race")),
    # 2023: not read in the FIA text. Points from [7], weekend and breach as still written in [2], 39.1 and 40.9
    SeasonRules(2023, sprint_weekend=("qualifying", "sprint_qualifying", "sprint", "race"),
                breach_before_sprint=("sprint", "race")),
    SeasonRules(2024),                        # timetable and parc ferme from [8]: [2] is older than that change
    SeasonRules(2025, fastest_lap=0),         # [6]; qualifying times carried over from 2024, not read for 2025
    SeasonRules(2026, ALWAYS, fastest_lap=0, tie_by_qualifying=True,
                qualifying=QualifyingFormat(minutes=(18.0, 15.0, 13.0), breaks=(7.0, 7.0))),  # [R] 4, 5
)}


def season_rules(season: int) -> SeasonRules:
    if season not in _SEASONS:
        raise ValueError(f"no rules for {season}; known seasons: {sorted(_SEASONS)}")
    return _SEASONS[season]


# ---------------------------------------------------------------- one race

@dataclass(frozen=True)
class RaceResult:
    """A finished race or sprint. `order` holds every car that started, best first, `laps` what each completed.

    Time penalties must already be in `order`. Cars are sorted by laps here, so a car that stopped on the last
    lap may stand behind lapped finishers in `order`.
    """
    order: tuple[int, ...]
    laps: tuple[int, ...]
    planned_laps: int               # already less the laps of a start behind the safety car
    green_laps: int | None = None   # the leader's laps without safety car (2026: in a row); None: all of them
    stopped: bool = False           # ended by a red flag and not resumed
    fastest_lap: int | None = None  # car with the fastest valid lap
    disqualified: frozenset[int] = frozenset()
    sprint: bool = False
    tied: tuple[tuple[int, ...], ...] = ()  # cars that share a place

    def __post_init__(self):
        if not self.order or len(self.order) != len(self.laps) or len(set(self.order)) != len(self.order):
            raise ValueError("a result needs each car once, with its laps")
        if min(self.laps) < 0 or max(self.laps) > self.planned_laps or self.planned_laps < 1:
            raise ValueError("completed laps must lie between 0 and the planned laps")
        if not {self.fastest_lap, *self.disqualified} - {None} <= set(self.order):
            raise ValueError("the fastest lap and disqualifications must belong to cars that started")
        if self.green_laps is not None and not 0 <= self.green_laps <= self.planned_laps:
            raise ValueError("green laps must lie between 0 and the planned laps")
        if not self.ranked:
            raise ValueError("every car is disqualified")
        for group in self.tied:
            places = sorted(self.classified.index(c) for c in group if c in self.classified)
            if not group or len(places) != len(group) or places != list(range(places[0], places[0] + len(group))):
                raise ValueError(f"cars {group} cannot share a place: they must be classified next to each other")

    @property
    def ranked(self) -> tuple[int, ...]:
        """All cars but the disqualified: by laps, then as they came in."""
        done = dict(zip(self.order, self.laps))
        return tuple(sorted((c for c in self.order if c not in self.disqualified), key=lambda c: -done[c]))

    @property
    def leader_laps(self) -> int:
        return dict(zip(self.order, self.laps))[self.ranked[0]]

    @property
    def classified(self) -> tuple[int, ...]:
        """Cars with at least 90% of the winner's laps, rounded down [R] 5 (B2.5.5), also if they stopped."""
        done, needed = dict(zip(self.order, self.laps)), 9 * self.leader_laps // 10
        return tuple(c for c in self.ranked if done[c] >= needed)

    @property
    def places(self) -> dict[int, int]:
        """Place of each classified car, 1 = winner. Cars in a dead heat have the same one."""
        place = {car: i for i, car in enumerate(self.classified, 1)}
        shared = {c: min(place[o] for o in group) for group in self.tied for c in group}
        return place | shared


def race_points(result: RaceResult, rules: SeasonRules) -> dict[int, float]:
    """Points of every car that scored. Cars in a dead heat share the sum of their places."""
    scale, places = _scale(result, rules), result.places
    holders = Counter(places.values())
    points = {car: sum(scale[p - 1:p - 1 + holders[p]]) / holders[p] for car, p in places.items()}
    car = result.fastest_lap
    counts = scale and rules.fastest_lap and not result.sprint and _share_done(result, FASTEST_LAP_SHARE)
    if counts and places.get(car, FASTEST_LAP_PLACES + 1) <= FASTEST_LAP_PLACES:
        points = points | {car: points[car] + rules.fastest_lap}
    return {c: p for c, p in points.items() if p > 0}


def _scale(result: RaceResult, rules: SeasonRules) -> tuple[int, ...]:
    """The points for each place after this many laps; empty if there are none."""
    shorter = result.leader_laps < result.planned_laps
    looked_at = {STOPPED: shorter and result.stopped, SHORTER: shorter, ALWAYS: True}[rules.reduced_when]
    if not looked_at:
        return SPRINT if result.sprint else RACE
    green = result.leader_laps if result.green_laps is None else result.green_laps
    if min(green, result.leader_laps) < MIN_GREEN_LAPS:
        return ()
    if result.sprint:
        return SPRINT if _share_done(result, SPRINT_SHARE) else ()
    return next(points for share, points in BANDS if _share_done(result, share))


def _share_done(result: RaceResult, percent: int) -> bool:
    """In whole numbers: exactly 75% must not fail through rounding."""
    return 100 * result.leader_laps >= percent * result.planned_laps


# ---------------------------------------------------------------- championship

@dataclass(frozen=True)
class Standing:
    name: Hashable   # a car number, or a team
    points: float
    position: int    # shared by two names only if every tie-break fails
    places: tuple[int, ...]  # how often first, second... in races


def standings(results: Iterable[RaceResult], rules: SeasonRules, team_of: Mapping[int, Hashable] | None = None,
              qualifying: Iterable[Sequence[int]] = (),
              adjust: Mapping[Hashable, float] | None = None) -> list[Standing]:
    """Drivers' table, or the teams' with `team_of`. A car number stands for its driver all season.

    Ties go to whoever has more first places, then second places, and so on [R] 1-4. The text says "places in a
    race", so sprints are left out. From 2026 the same count over the `qualifying` orders follows; before, the FIA
    decides, and here both names keep the same position. `adjust` adds points the stewards took away, for example.
    """
    results, name = list(results), (lambda c: c) if team_of is None else (lambda c: team_of[c])
    points: Counter = Counter()
    races: dict[Hashable, Counter] = {name(c): Counter() for r in results for c in r.order}
    starts: dict[Hashable, Counter] = {n: Counter() for n in races}
    for result in results:
        for car, scored in race_points(result, rules).items():
            points[name(car)] += scored
        for car, place in () if result.sprint else result.places.items():
            races[name(car)][place] += 1
    for order in qualifying if rules.tie_by_qualifying else ():
        for place, car in enumerate(order, 1):
            starts.setdefault(name(car), Counter())[place] += 1
    if unknown := set(adjust or {}) - set(races):
        raise ValueError(f"points adjusted for names without a race: {unknown}")
    for who, change in (adjust or {}).items():
        points[who] += change
    return _ranked(points, races, starts)


def _ranked(points: Counter, races: dict[Hashable, Counter], starts: dict[Hashable, Counter]) -> list[Standing]:
    def counted(counts: Counter) -> tuple[int, ...]:
        return tuple(counts[p] for p in range(1, max(counts, default=0) + 1))

    # A tuple that goes on beats an equal shorter one, which is what countback asks for
    key = {n: (round(points[n], 6), counted(races[n]), counted(starts[n])) for n in races}
    table = sorted(sorted(races, key=str), key=key.__getitem__, reverse=True)
    return [Standing(n, points[n], 1 + sum(key[o] > key[n] for o in table), key[n][1]) for n in table]
