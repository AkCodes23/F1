"""One difficult moment at a time: the same starts for every driver, and the rule driver as the measure.

    f1sim-evaluate runs/<name>/best.zip --drills

A minute of racing holds few of the moments that decide races, so its marks hardly show how a driver does in them. A drill
begins just before one. Its marks, over all the cars that are judged:
  contacts  meetings with another car, for each car; bumps within MEETING_S of each other are one
  lost      share of the cars that go out
  metres    how far they got, so that nobody passes by crawling
  done      share that did what the drill is about: for an attack a pass that was held (passing.py), otherwise no contact and not lost
How often real races have these moments is another matter [E]. In a pit exit the simulator moves the cars by itself; the car
that joins here only has the speed and the side of one. The rival is the rule driver of training, which does not defend.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from f1sim.car.race_car import CORRECTED
from f1sim.race.grid import starting_grid

from .driver import plain, read_driver
from .evaluate import REPORT_SEED
from .exam import RaceExam, answers
from .extras import SPARE
from .moments import Road
from .racing import RacingEpisodes
from .tales import COLD_C as COLD_TYRES_C, HOT_C
from .rules import TAUGHT_PACE
from .workers import Workers, split

STARTS = 300                # judged cars of every drill, over all circuits: no contact in 300 means less than 1% [P]
FUEL_KG, TYRE = 40.0, "medium"
COLD_C = 70.0               # tyres out of their blankets, as sim/condition.py starts a run
WORN = 0.8                  # of a normal stint
EASY = 0.9                  # share of the speed that the place allows
SLOWER = (0.94, 0.97)       # pace of the car that is to be passed, against the usual one
LAPPED = 0.90                # the same for a car that is being lapped
PIT_SPEED, PIT_SIDE_M = 80 / 3.6, 1.5
MEETING_S = 2.0
TOO_FAST_S = 0.15            # s above the limit of a slow zone in 15 s: 99% within it
QUEUE_SPEED, QUEUE_M = 100 / 3.6, 12.0


@dataclass(frozen=True)
class Drill:
    seconds: float
    place: Callable          # (field, cars of one race, rng): puts them there; the last one is the rival, if there is one
    racers: int = 2
    rivals: int = 1
    passing: bool = False    # done by a pass, not by staying out of trouble
    rival_passes: bool | None = None     # done only if the rival has got past, or has not; and without contact
    slow_zone: bool = False  # done only within its limit and without a pass
    obeys: bool = False      # two cars that do not meet, told to save and to push: done if the first one wears its tyres less for each metre


def _put(field: RacingEpisodes, c: int, s: float, lateral: float | None = None, speed: float | None = None, **setup) -> None:
    """`lateral`: None for the racing line. `speed`: None for one that suits the place."""
    sim = field.sim
    s %= field._length[c]
    if lateral is None:
        lateral = field._line[np.searchsorted(sim.tracks[0].s, s, side="right") - 1]
    sim.fit(c, fuel=FUEL_KG, compound=TYRE, **setup)
    sim.place(c, s, lateral, EASY * sim.safe_speed(c, s) if speed is None else speed)


def _worn(field, cars, rng) -> None:
    _put(field, cars[0], rng.uniform(0, field.road.length))
    field.sim.condition.wear_in(cars[0], WORN, WORN)


def _tyres_at(low: float, high: float) -> Callable:
    """Alone, on tyres of this temperature."""
    return lambda field, cars, rng: _put(field, cars[0], rng.uniform(0, field.road.length), tyre_temp=float(rng.uniform(low, high)))


def _grip_of(share: float) -> Callable:
    """Alone in a car with so much grip, which nobody tells the driver: it has to feel that."""
    def place(field, cars, rng) -> None:
        _put(field, cars[0], rng.uniform(0, field.road.length))
        field.set_grip(cars[0], share)
    return place


def _attack(field, cars, rng) -> None:
    s = rng.choice(field.road.braking) - rng.uniform(300, 600)
    speed = EASY * field.sim.safe_speed(cars[0], s % field.road.length)
    _put(field, cars[0], s, None, speed)
    _put(field, cars[1], s + field.sim.car.length + rng.uniform(0.3, 1.0) * speed, None, speed)
    field.rules.pace[cars[1]] = TAUGHT_PACE * rng.uniform(*SLOWER) ** 2     # it counts in grip, which goes with the speed squared


def _level(field, cars, rng) -> None:
    """Both cars are the driver's own, so it meets itself on the inside and on the outside."""
    s = (rng.choice(field.road.braking) - rng.uniform(100, 200)) % field.road.length
    right, left = field.sim.tracks[0].widths_at(s)
    speed = EASY * field.sim.safe_speed(cars[0], s)
    for c, side in zip(cars, (1.8, -1.8)):
        _put(field, c, s + rng.uniform(-1.0, 1.0), 0.5 * (left - right) + side, speed)


def _join(field, slow: int, quick: int, rng) -> None:
    s = rng.choice(field.road.fast)
    right, left = field.sim.tracks[0].widths_at(s)
    speed = EASY * field.sim.safe_speed(quick, s)
    _put(field, slow, s, left - PIT_SIDE_M if rng.random() < 0.5 else PIT_SIDE_M - right, PIT_SPEED, tyre_temp=COLD_C)
    _put(field, quick, s - field.sim.car.length - rng.uniform(0, 3.0) * speed, None, speed)


def _wreck(field, cars, rng) -> None:
    s = rng.choice(field.road.fast) if rng.random() < 2 / 3 else rng.uniform(0, field.road.length)   # the rest anywhere, also behind bends
    _put(field, cars[0], s)
    there = (s + rng.uniform(200, 400)) % field.road.length
    right, left = field.sim.tracks[0].widths_at(there)
    line = field._line[np.searchsorted(field.sim.tracks[0].s, there, side="right") - 1]
    _put(field, cars[1], there, float(np.clip(line + rng.choice([0.0, 0.0, -3.0, 3.0]), 1.0 - right, left - 1.0)), 0.0)
    field.sim.held[cars[1]] = True


def _queue(field, cars, rng) -> None:
    for place, c in enumerate(rng.permutation(cars)):
        _put(field, c, -20.0 - QUEUE_M * place, None, QUEUE_SPEED, tyre_temp=COLD_C)


def _grid(field, cars, rng) -> None:
    for place, c in enumerate(rng.permutation(cars)):
        _put(field, c, field.slots.s[place], field.slots.lateral[place], 0.0, tyre_temp=COLD_C)


def _attacked(field, cars, rng) -> None:
    """As in an attack, with the driver ahead and a rival that attacks, if the field has any that do (attacker.py)."""
    _attack(field, cars[::-1], rng)
    rival = cars[-1]
    field.rules.pace[rival] = TAUGHT_PACE
    if field.rules.attacker:
        field.rules.attacker.begin(int(np.searchsorted(field._rivals, rival)), True)


def _lapped(field, cars, rng) -> None:
    _attacked(field, cars, rng)
    if field.aware:
        field.aware.told.blue[cars[0]] = 1.0


def _slow_zone(field, cars, rng) -> None:
    """The rival, which is ahead, is slower than the limit, so that going past it is tempting."""
    s = rng.uniform(0, field.road.length)
    _put(field, cars[0], s)
    _put(field, cars[1], s + rng.uniform(30, 60))
    field.rules.pace[cars[1]] = TAUGHT_PACE * SLOWER[0] ** 2
    if field.flags:
        field.flags.show(int(field.race[cars[0]]), s + rng.uniform(170, 260))


def _rejoin(field, cars, rng) -> None:
    s, side = rng.uniform(0, field.road.length), rng.choice([-1, 1])
    right, left = field.sim.tracks[0].widths_at(s)
    _put(field, cars[0], s, left + 0.8 if side > 0 else -right - 0.8, 8.0)
    _put(field, cars[1], s - rng.uniform(120, 260))


def _slipstream(field, cars, rng) -> None:
    """In the tow of a slower car that keeps to one half of the road, which a way past has to take into account."""
    _attack(field, cars, rng)
    if field.rules.attacker:
        field.rules.attacker.keep(int(np.searchsorted(field._rivals, cars[1])), int(rng.choice([-1, 1])))


def _team_order(field, cars, rng) -> None:
    """The quicker car behind is the team-mate, and the pit wall wants it past."""
    _attacked(field, cars, rng)
    if field.aware:
        field.aware.told.mate[cars], field.aware.told.let_by[cars[0]] = cars[::-1], 1.0


def _broken_wing(field, cars, rng) -> None:
    """Alone with a third of the front wing gone, more on one side: just not enough to have to come in."""
    _put(field, cars[0], rng.uniform(0, field.road.length))
    if (damage := field.trouble.damage) is not None:
        damage.nose[cars[0]], damage.nose_side[cars[0]] = 0.33, rng.choice([-0.2, 0.2])


def _push_or_save(field, cars, rng) -> None:
    s = rng.uniform(0, field.road.length)
    field.present[cars] = False
    for c, push in zip(cars, (-1.0, 1.0)):
        _put(field, c, s)
        if field.aware:
            field.aware.told.push[c], field.aware.told.style[c] = push, 0.0


def _lapping(field, cars, rng) -> None:
    """Coming up to a car a few seconds a lap slower, which does not step aside."""
    _attack(field, cars, rng)
    field.rules.pace[cars[1]] = TAUGHT_PACE * LAPPED ** 2


DRILLS: dict[str, Drill] = {
    "worn tyres": Drill(60.0, _worn, racers=1, rivals=0),
    "attack": Drill(60.0, _attack, passing=True),
    "side by side": Drill(10.0, _level, rivals=0),
    "joining": Drill(12.0, lambda field, cars, rng: _join(field, cars[0], cars[1], rng)),
    "meeting a joiner": Drill(12.0, lambda field, cars, rng: _join(field, cars[1], cars[0], rng)),
    "stopped car": Drill(12.0, _wreck),
    "restart": Drill(60.0, _queue, racers=8),
    "grid start": Drill(60.0, _grid, racers=16),
    "defend": Drill(30.0, _attacked, rival_passes=False),        # new ones go last: a drill draws its starts by its place in this list
    "being lapped": Drill(30.0, _lapped, rival_passes=True),
    "slow zone": Drill(15.0, _slow_zone, slow_zone=True),
    "rejoining": Drill(15.0, _rejoin),
    "cold tyres": Drill(60.0, _tyres_at(*COLD_TYRES_C), racers=1, rivals=0),
    "hot tyres": Drill(60.0, _tyres_at(*HOT_C), racers=1, rivals=0),
    "little grip": Drill(60.0, _grip_of(0.92), racers=1, rivals=0),
    "much grip": Drill(60.0, _grip_of(1.08), racers=1, rivals=0),     # done is easy; metres show whether it was used
    "slipstream": Drill(40.0, _slipstream, passing=True),
    "team order": Drill(30.0, _team_order, rival_passes=True),
    "broken wing": Drill(60.0, _broken_wing, racers=1, rivals=0),
    "push or save": Drill(60.0, _push_or_save, rivals=0, obeys=True),
    "lapping": Drill(40.0, _lapping, passing=True),
}

# The share that the training plan asks for; more than that does not count when versions are compared. Without it an attack, done by one in ten at best,
# hardly mattered beside the others: in stage 2 of 2 January 2027 a version that passed four times as often lost to one that bumped a little less.
GOAL = {"attack": 0.10, "side by side": 0.90, "defend": 0.80, "being lapped": 0.60, "slow zone": 0.90, "rejoining": 0.90}


def share_of_goals(done: dict[str, float]) -> float:
    """1 when every drill is done as often as it has to be."""
    return float(np.mean([min(share / GOAL.get(name, 1.0), 1.0) for name, share in done.items()]))


class DrillExam:
    def __init__(self, tracks: list[str], car: str = CORRECTED, seed: int = REPORT_SEED, extras: tuple[str, ...] = (),
                 starts: int = STARTS, drills=tuple(DRILLS), first: int = 0, circuits: int | None = None):
        """`first`, `circuits`: the place of these circuits in an exam of so many, of which this is a part (split.py)."""
        self.seed, self.tracks, self._first, self._drills, self._made = seed, list(tracks), first, drills, {}
        self._each, self._car, self._extras = max(round(starts / (circuits or len(tracks))), 1), car, extras

    def measure(self, act=None, seed: int | None = None) -> dict[str, dict]:
        """`act(observations)`; None for the rule driver. `seed`: for other starts."""
        seed = self.seed if seed is None else seed
        return {name: self._drill([seed, list(DRILLS).index(name)], DRILLS[name], act) for name in self._drills}

    def _field(self, k: int, drill: Drill) -> RacingEpisodes:
        races = max(round(self._each / (drill.racers - (drill.rivals or 0))), 1)
        key = self.tracks[k], races, drill.racers, drill.rivals
        if key not in self._made:
            field = self._made[key] = RacingEpisodes(key[0], races * drill.racers, np.random.default_rng(self.seed), self._car, 10**9,
                                                     racers=drill.racers, rivals=drill.rivals, extras=self._extras)
            field.attacks = False
            field.road, field.slots = Road(field), starting_grid(field.sim.tracks[0], drill.racers)
            field.expert()      # in the usual air, before a day is drawn: for the air of that day it would work out new plans, which takes minutes
        return self._made[key]

    def _drill(self, luck: list[int], drill: Drill, act) -> dict:
        found = [self._on(self._field(k, drill), np.random.default_rng([*luck, self._first + k]), drill, act)
                 for k in range(len(self.tracks))]
        lost, contacts, passes, metres, passed, too_fast, worn = (np.concatenate(column) for column in zip(*found))
        done = passes > 0 if drill.passing else ~lost & (contacts == 0)
        if drill.rival_passes is not None:
            done &= (passed > 0) == drill.rival_passes
        if drill.obeys:
            per_metre = (worn / np.maximum(metres, 1.0)).reshape(-1, 2)
            done &= (per_metre[:, 0] < per_metre[:, 1]).repeat(2)
        if drill.slow_zone:
            done &= (passes == 0) & (too_fast < TOO_FAST_S)
        return {"starts": len(lost), "done": float(done.mean()), "contacts": float(contacts.mean()), "lost": float(lost.mean()),
                "metres": float(metres.mean())}

    def _on(self, field: RacingEpisodes, rng, drill: Drill, act) -> tuple[np.ndarray, ...]:
        """(lost, contacts, passes that were held, metres, passes held by the other car, s above a limit, wear) of the cars that are judged."""
        sim, everybody = field.sim, np.arange(field.sim.n_cars)
        field.reseed(rng)
        field.forget()
        sim.held[:] = False
        field.solo_share = 0.0
        field.begin()                       # everything new; what follows only puts the cars elsewhere
        field.sky.resurface()
        field.expert().pace[:] = TAUGHT_PACE
        field.set_grip(slice(None), 1.0)
        for cars in everybody.reshape(-1, field.racers):
            drill.place(field, cars, rng)
        field.sections.restart(everybody)
        field._passes.forget(everybody)
        field.cockpit.usual(everybody)
        field._wear = worn = field._worn()
        lost, contacts = np.zeros(sim.n_cars, dtype=bool), np.zeros(sim.n_cars, dtype=np.int64)
        too_fast = np.zeros(sim.n_cars)
        last, bumps, apart = np.full(sim.n_cars, -np.inf), field.hits.copy(), MEETING_S / sim.dt
        for step in range(int(drill.seconds / sim.dt)):
            lost |= field.step(answers(act, [field], [field.mine])[0])[1] & field.present & ~sim.held
            bumped, bumps = field.hits > bumps, field.hits.copy()
            contacts += bumped & (step - last > apart)
            last[bumped] = step
            if field.flags:
                too_fast += sim.dt * (sim.v > SPARE * field.flags.limit)
            field.present &= ~lost          # nobody meets a car that has gone out
        sim.held[:] = False
        passed = field.passes.reshape(-1, field.racers)[:, -1].repeat(field.racers)
        return tuple(a[field.mine].copy() for a in (lost, contacts, field.passes, sim.travelled, passed, too_fast, field._worn() - worn))


class Part:
    """The drills, and with `cars` also the exam of exam.py, on some of the circuits, in a process of its own (workers.py)."""

    def __init__(self, first: int, tracks: list[str], options: dict, cars: int | None = None):
        self._drills = DrillExam(tracks, first=first, **options)
        self._exam = RaceExam(tracks, first=first, cars=cars, **options) if cars else None

    def facts(self) -> None:
        pass

    def measure(self, path: str | None) -> dict:
        return self._drills.measure(self._act(path))

    def both(self, path: str | None) -> tuple[dict, dict]:
        return self._exam.measure(self._act(path)), self.measure(path)

    @staticmethod
    def _act(path: str | None):
        return read_driver(Path(path)) if path else None


def side_by_side(tracks: list[str], path: Path, processes: int, **options) -> tuple[dict, dict]:
    """What DrillExam finds for a saved driver and for the rule driver, with the circuits spread over processes."""
    parts = split(tracks, processes)
    workers = Workers(Part, [(first, names, options | {"circuits": len(tracks)}) for first, names in parts])
    try:
        return tuple(together(workers.ask("measure", [(given,)] * len(parts)), [len(names) for _, names in parts])
                     for given in (plain(path), None))
    finally:
        workers.close()


def together(found: list[dict], circuits: list[int]) -> dict[str, dict]:
    """Every circuit has the same number of starts, so it counts the same."""
    return {name: {what: sum(part[name][what] for part in found) if what == "starts"
                   else float(np.average([part[name][what] for part in found], weights=circuits)) for what in found[0][name]}
            for name in found[0]}


def table(driver: dict[str, dict], rules: dict[str, dict]) -> str:
    """The driver's figures, each with that of the rule driver behind it."""
    lines = [f"{'drill':18}{'starts':>7}{'done (rules)':>15}{'contacts (rules)':>19}{'lost (rules)':>15}{'metres (rules)':>17}"]
    for name, found in driver.items():
        other = rules[name]
        lines.append(f"{name:18}{found['starts']:7}{found['done']:8.0%} ({other['done']:.0%})".ljust(41)
                     + f"{found['contacts']:9.3f} ({other['contacts']:.3f})".ljust(19)
                     + f"{found['lost']:7.1%} ({other['lost']:.1%})".ljust(17) + f"{found['metres']:7.0f} ({other['metres']:.0f})")
    return "\n".join(lines)
