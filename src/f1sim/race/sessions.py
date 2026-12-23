"""Runs the sessions of a weekend: the rules are those of weekend.py, the driving is done by a `Simulator`.

`run_weekend` asks the simulator for two things only, laps in qualifying and a race, so a test can use a fake one.
A simulator with a `contest` runs the whole qualifying itself, after practice: `TeamSimulator` of team_weekend.py.
`RealSimulator` does it with BatchSim and Race and the drivers of viewer/field.py. What it leaves out, and the other one has:
  - In qualifying every car is alone on the road, fresh, light and dry, and stops after its first timed lap: the car is always
    the same there, so another lap would give the same time. Three segments therefore mostly repeat one order.
  - There is no practice, and nobody changes the set-up, so parc ferme has nothing to forbid.
Neither can start cars from the pit lane: they start from the last places [E].
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np

from .points import QualifyingFormat
from .season import Entry, Round, RoundResult
from .weekend import Qualifying, StartingGrid, Weekend

YEAR = 2025
# Of the real length. The shortest segment, 8 minutes, becomes 160 s: the slowest car (0.58 of the grip) needs about 136 s by its
# speed plan for a lap of Spa, and has to begin its flying lap before the flag [E]
QUALIFYING_SHARE = 1 / 3
SPRINT_SHARE = 100 / 305      # a sprint is about 100 km long and a race 305 km
ATTEMPT_S = 400.0             # a car that takes longer for a lap from standing and a flying one gives up [E]
RACE_LAP_S, RACE_SPARE_S = 300.0, 600.0  # a race that takes longer than this per lap, and this on top, is ended [E]
FULL_FIELD = 16


class TimedLap(NamedTuple):
    car: int
    ended: float    # s after the start of the segment
    seconds: float


@dataclass(frozen=True)
class RaceOutcome:
    order: tuple[int, ...]      # every car that started, best first, with time penalties
    laps: Mapping[int, int]     # completed by each car
    fastest_lap: int | None = None
    stopped: bool = False       # it had to be ended early


class Simulator(Protocol):
    def qualify(self, track: str, cars: Sequence[int], seconds: float) -> list[TimedLap]:
        """The timed laps of these cars in a segment of so many seconds, in any order. One begun in time may end later."""

    def race(self, track: str, order: Sequence[int], laps: int, seed: int) -> RaceOutcome:
        """A race of all cars; `order` is the grid, pole first."""


def sprint_laps(laps: int) -> int:
    return max(1, round(laps * SPRINT_SHARE))


def start_order(grid: StartingGrid) -> tuple[int, ...]:
    """The grid without empty slots, and the cars from the pit lane behind it."""
    return tuple(c for c in grid.slots if c is not None) + grid.pit_lane


def run_weekend(simulator: Simulator, event: Round, team_of: Mapping[int, str], laps: int, seed: int,
                say: Callable[[str], None] = lambda text: None, year: int = YEAR,
                penalties: Mapping[int, int] | None = None) -> RoundResult:
    """All sessions of one round, in the order of the rules. `say` is told what begins. `penalties`: places on the grid of the
    Grand Prix that cars lose, such as for parts (components.py)."""
    weekend = new_weekend(event, team_of, laps, year)
    run_sessions(simulator, weekend, event, seed, say, penalties)
    return result_of(weekend, event)


def new_weekend(event: Round, team_of: Mapping[int, str], laps: int, year: int = YEAR) -> Weekend:
    return Weekend(year, team_of, laps, sprint_laps(laps) if event.sprint else None)


def run_sessions(simulator: Simulator, weekend: Weekend, event: Round, seed: int, say: Callable[[str], None] = lambda text: None,
                 penalties: Mapping[int, int] | None = None, until: str | None = None) -> None:
    """The sessions that are left, or those before `until`: the race window drives the Grand Prix itself (viewer/season_race.py)."""
    while (name := weekend.next_session) and name != until:
        say(f"{event.name}: {name.replace('_', ' ')}")
        if name in weekend.laps:
            _race(simulator, weekend, event, name, [seed, event.number, weekend.sessions.index(name)],
                  penalties if name == "race" else None)
        elif hasattr(simulator, "contest"):
            simulator.contest(weekend, event.track, _chance([seed, event.number, weekend.sessions.index(name)]))
        else:
            _qualify(simulator, weekend, event.track)


def result_of(weekend: Weekend, event: Round) -> RoundResult:
    classified, rest = weekend.qualifying["qualifying"].classification()
    return RoundResult(event.number, classified + rest, weekend.results["race"], weekend.results.get("sprint"))


def _qualify(simulator: Simulator, weekend: Weekend, track: str) -> None:
    real = weekend.rules.sprint_qualifying if weekend.next_session == "sprint_qualifying" else weekend.rules.qualifying
    fmt: QualifyingFormat = real.scaled(QUALIFYING_SHARE)
    session, start = weekend.start_qualifying(fmt=fmt), 0.0
    for minutes, pause in zip(fmt.minutes, (*fmt.breaks, None)):
        _feed(session, start, simulator.qualify(track, session.running, 60.0 * minutes))
        if pause is not None:
            start = start + 60.0 * minutes + 60.0 * pause
            session.advance(start)
    session.finish()


def _feed(session: Qualifying, start: float, laps: Iterable[TimedLap]) -> None:
    """Tell the session what happened, in order of time: its clock never runs back."""
    for car in session.running:
        session.left_pits(start, car)
    events = [(start + lap.ended, 1, lap) for lap in laps] + [(start + lap.ended - lap.seconds, 0, lap) for lap in laps]
    for time, ended, lap in sorted(events):
        if ended:
            session.lap(time, lap.car, lap.seconds)
        else:
            session.began_lap(time, lap.car)


def _race(simulator: Simulator, weekend: Weekend, event: Round, name: str, seed: Sequence[int],
          penalties: Mapping[int, int] | None) -> None:
    order, chance = start_order(weekend.grid(name, penalties=penalties)), _chance(seed)
    finish(weekend, name, simulator.race(event.track, order, weekend.laps[name], chance))


def grand_prix_start(weekend: Weekend, event: Round, seed: int, penalties: Mapping[int, int] | None = None) -> tuple[tuple[int, ...], int]:
    """(cars from pole to the last place, seed of the race) of the Grand Prix, the same as run_weekend would use."""
    return (start_order(weekend.grid("race", penalties=penalties)),
            _chance([seed, event.number, weekend.sessions.index("race")]))


def finish(weekend: Weekend, name: str, done: RaceOutcome) -> None:
    """Write down what a race brought."""
    planned = weekend.laps[name]
    laps = {car: min(int(n), planned) for car, n in done.laps.items()}
    weekend.finish(name, done.order, laps, fastest_lap=done.fastest_lap, stopped=done.stopped)


def _chance(seed: Sequence[int]) -> int:
    """Its own luck for every session of every season."""
    return int(np.random.SeedSequence(seed).generate_state(1)[0] >> 1)


# ---------------------------------------------------------------- the real simulator

def new_entries(cars: int | None = None) -> tuple[Entry, ...]:
    """Who can race: the trained models and the rules, or so many rule-based drivers, two to a team. Teams are those of the roster."""
    from .field import trained_field
    from .roster import line_up

    names = None if cars else [entrant.name for entrant in trained_field()]
    return tuple(Entry(row["name"], row["team"]) for row in line_up(cars or len(names), names))


def field_of(entries: Sequence[Entry], seed: int) -> tuple:
    """The drivers of a season in its order, found by name: there may be more models by now, or fewer. The pace of a
    rule-based driver stays the same all season."""
    from f1sim.race.drivers import PACE_MEAN, PACE_SPREAD

    from .field import Entrant, trained_field
    from .roster import line_up

    pace = np.random.default_rng(seed).normal(PACE_MEAN, PACE_SPREAD, FULL_FIELD).clip(0.92, 1.0)
    known = {row["name"]: Entrant(row["name"], pace=float(p)) for row, p in zip(line_up(FULL_FIELD), pace)}
    if any(entry.name not in known for entry in entries):
        known = known | {entrant.name: entrant for entrant in trained_field()}
    if missing := [entry.name for entry in entries if entry.name not in known]:
        raise ValueError(f"no driver on this computer for {', '.join(missing)}")
    return tuple(known[entry.name] for entry in entries)


class RealSimulator:
    """`field`: an Entrant (viewer/field.py) per car. Models only drive where they were trained, and on the car they know.

    `engine_wear`: set it before a weekend, per car, if the season counts parts. Afterwards `stress` and `failed` say how hard
    the engines were used in the last race and which broke (components.py). Such a season needs a new simulator each weekend."""

    engine_wear: Sequence[float] | None = None
    stress: tuple[float, ...] = ()
    failed: tuple[bool, ...] = ()

    def __init__(self, field: Sequence):
        from f1sim.car.race_car import CORRECTED as CAR

        self.field = tuple(field)
        self.models = any(entrant.policy for entrant in self.field)
        self.car = next((entrant.car for entrant in self.field if entrant.policy), CAR)
        self.pace = np.array([entrant.pace for entrant in self.field])

    def _policies(self, track: str) -> list:
        return [entrant.policy if track in entrant.tracks else None for entrant in self.field]

    def qualify(self, track: str, cars: Sequence[int], seconds: float) -> list[TimedLap]:
        """Each car drives a lap from standing and a flying one. A car that leaves the road starts again while there is time."""
        from dataclasses import replace

        from f1sim.car.race_car import CORRECTED, race_car
        from f1sim.sim.batch import BatchSim
        from f1sim.sim.engine_age import EngineAge
        from f1sim.sim.weather import Sky, Weather
        from f1sim.track.facts import FACTS

        if not cars:
            return []
        effects = []
        density = None
        if self.car == CORRECTED:
            weather = replace(Weather(), altitude=FACTS[track].altitude_m)
            density = weather.density
            effects.append(Sky(weather))
        if self.engine_wear is not None:
            effects.append(EngineAge([self.engine_wear[c] for c in cars]))
        car = race_car(self.car, track, density) if density is not None else race_car(self.car, track)
        sim, laps = BatchSim([track], len(cars), car, effects=effects), []
        policies = self._policies(track)
        act = _alone(sim, [policies[c] for c in cars], self.pace[list(cars)])
        busy, clock = np.ones(len(cars), dtype=bool), 0.0
        while busy.any():
            sim.off |= ~busy  # a car that is off the road stands still
            sim.step(act(busy))
            clock += sim.dt
            for i in np.flatnonzero(busy & (sim.laps >= 2)):
                laps.append(TimedLap(cars[i], clock - float(sim.lap_clock[i]), float(sim.last_lap[i])))
            failed = busy & (sim.laps < 2) & (sim.off | (sim.t > ATTEMPT_S))
            busy &= (sim.laps < 2) & ~((clock >= seconds) & (failed | (sim.laps < 1)))
            for i in np.flatnonzero(failed & busy):
                sim.place(i, 0.0)
        return laps

    def race(self, track: str, order: Sequence[int], laps: int, seed: int) -> RaceOutcome:
        """With everything simulated, as the window of viewer/grand_prix.py shows it, only without the window."""
        race, control, drivers = self._open(track, order, laps, seed)
        longest = RACE_LAP_S * laps + RACE_SPARE_S
        while not race.finished and race.t < longest:
            race.step(drivers.act())
            control.update()
        return self.outcome(race, control)

    def outcome(self, race, control) -> RaceOutcome:
        """What a race that is over brought, and how its engines are."""
        self._look_at_engines(race.sim)
        return RaceOutcome(tuple(int(c) for c in control.classification()),
                           {c: int(n) for c, n in enumerate(race.laps_done)}, race.fastest_lap, not race.finished)

    def _look_at_engines(self, sim) -> None:
        if self.engine_wear is None:
            return
        from f1sim.sim.damage import ENGINE, Damage
        from f1sim.sim.engine_age import EngineAge

        age, damage = (next(e for e in sim.effects if isinstance(e, kind)) for kind in (EngineAge, Damage))
        broke = self.failed or (False,) * sim.n_cars  # in the sprint of the same weekend
        self.stress = tuple(round(float(s), 4) for s in age.stress())
        self.failed = tuple(bool(a or b) for a, b in zip(broke, damage.failed[:, ENGINE]))

    def _open(self, track: str, order: Sequence[int], laps: int, seed: int) -> tuple:
        """As RaceSession._open does, which has no place for a grid."""
        from f1sim.car.race_car import CORRECTED

        from .control import ControlParams
        from .full_race import full_race
        from .models import ModelDrivers
        from .realism import SEASON
        from .red_flag import race_control
        from .saving import Saving

        realism = SEASON if self.car == CORRECTED else None
        race = full_race(track, len(self.field), laps, self.car, seed=seed, order=order, realism=realism,
                         engine_wear=self.engine_wear)
        saving = Saving(race)
        control = race_control(race, ControlParams(neutralise=not self.models))
        return race, control, ModelDrivers(race, control, self._policies(track), saving=saving, pace=self.pace, fast=True)


def _alone(sim, policies: Sequence, pace: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Drivers for cars that do not meet: the models, and for the others the rules with their share of the grip."""
    from f1sim.sim.expert import ExpertDriver, plan_for
    from f1sim.sim.hands import in_this_air
    from f1sim.sim.practice import World

    from .paths import GRIP_LEVELS

    plan_car = in_this_air(sim)
    expert = ExpertDriver(sim, levels=[[plan_for(sim.names[0], plan_car, grip, True, World.of(sim))] for grip in GRIP_LEVELS])
    expert.level[:] = np.interp(-pace * GRIP_LEVELS[0], -np.array(GRIP_LEVELS), np.arange(len(GRIP_LEVELS)))
    models = np.array([policy is not None for policy in policies])

    def act(busy: np.ndarray) -> np.ndarray:
        actions, driving = expert.act(), np.flatnonzero(models & busy)
        if len(driving):
            seen = sim.observe(driving)
            for row, c in enumerate(driving):
                actions[c] = policies[c](seen[row: row + 1])[0]
        return actions
    return act
