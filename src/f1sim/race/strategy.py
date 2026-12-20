"""When to pit, and for which tyre. Knows nothing about the simulator: lap times come from a small stint model.

`best_plan` finds the fastest set of stops for the laps that are left, exactly. `decide` asks the same search
every lap whether stopping now beats stopping later, and adds what the cars around are worth. A learning driver
can use `observe`, `allowed` and `decision_of` instead.

[R] published, [P] physics, [E] estimate. Numbers marked [E] should be replaced by `fit_model` from simulated stints.
  [1] a dry race needs two different dry compounds unless an intermediate or wet was used; Monaco needs three sets
      FIA 2026 Sporting Regulations B6.1, as quoted by gpfans.com "FIA F1 2026 rule change Monaco Grand Prix"
  [2] slick to intermediate at 112% of the dry lap time, intermediate to wet at 118% (2025 wet)
      motorsport.com "What Pirelli wants to change about the F1 tyre nobody ever uses"
      The simulator's wet grip is fitted to these (sim/weather.py), and WET_LAPS below are its ideal laps.
Left out: safety cars, a limited number of sets, and the traffic a car rejoins in (give it as part of `pit_loss`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from f1sim.car.condition_params import COMPOUNDS, HARD, INTERMEDIATE, MEDIUM, SOFT, WET

SLICKS = (SOFT, MEDIUM, HARD)
NAMES = tuple(COMPOUNDS)

# Lap time as a share of the dry one at each depth of water: mean of ideal laps of Spielberg and Silverstone.
# tests/test_wet_crossovers.py fails if the simulator's wet grip moves away from them.
WATER_MM = (0.0, 0.01, 0.02, 0.04, 0.06, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)
WET_LAPS = {
    "slick": (1.0, 1.029, 1.053, 1.0907, 1.1192, 1.1589, 1.2154, 1.3955, 1.6176, 1.7745, 1.8948, 1.9915, 2.0715, 2.1988, 2.3784),
    "intermediate": (1.0187, 1.0708, 1.0919, 1.1106, 1.1192, 1.1273, 1.1342, 1.1388, 1.1405, 1.145, 1.1567, 1.177, 1.206, 1.2699, 1.3794),
    "wet": (1.0399, 1.0981, 1.1223, 1.1436, 1.1533, 1.1625, 1.1704, 1.1757, 1.1776, 1.1782, 1.1785, 1.1788, 1.1796, 1.1834, 1.2109),
}
WET_ROAD_MM = 0.06                          # from here on tyres wear as on a wet road [E]
WET_WEAR = 0.2                              # wear on a wet road as a share of dry [E]
FORECAST_LAPS = 10                          # the trend of the water is trusted this far ahead [E]
PLACE_WORTH = 1.5                           # s that gaining or keeping a place is worth [E]
FORMS = 16                                  # sets of 4 facts: soft, medium, hard, treaded tyre used
TREADED = 8


@dataclass(frozen=True)
class CompoundPace:
    """Seconds a lap compared with a new, warm medium on a dry road."""
    offset: float = 0.0
    warm_up: float = 0.0   # extra on the first lap of a set
    wear: float = 0.0      # per lap of age
    life: float = 30.0     # laps until the tyre falls off
    cliff: float = 0.05    # per lap squared beyond its life

    def __post_init__(self):
        values = (self.offset, self.warm_up, self.wear, self.life, self.cliff)
        if not np.all(np.isfinite(values)) or self.life < 0 or self.cliff < 0:
            raise ValueError("a compound needs finite numbers, and life and cliff not below zero")


PACES = (  # all [E]; lives and wear follow the stints that condition_params was tuned for
    CompoundPace(-0.5, 0.8, 0.10, 15.0), CompoundPace(0.0, 1.2, 0.06, 25.0), CompoundPace(0.5, 1.6, 0.04, 40.0),
    CompoundPace(0.0, 1.0, 0.40, 12.0), CompoundPace(0.0, 1.5, 0.80, 6.0))


@dataclass(frozen=True)
class StintModel:
    """Lap time from compound, tyre age, fuel and water."""
    base: float = 80.0               # s, dry lap on a new warm medium without fuel [E]
    fuel_cost: float = 0.03          # s a lap per kg [E]
    fuel_per_lap: float = 1.5        # kg [E]
    paces: tuple[CompoundPace, ...] = PACES

    def __post_init__(self):
        values = (self.base, self.fuel_cost, self.fuel_per_lap)
        if not np.all(np.isfinite(values)) or self.base <= 0 or self.fuel_per_lap < 0:
            raise ValueError("base must be above zero, fuel_per_lap not below")
        if len(self.paces) != len(COMPOUNDS):
            raise ValueError(f"paces needs {len(COMPOUNDS)} compounds")

    def lap_time(self, compound, age, fuel=0.0, water=0.0):
        """Seconds. `age`: laps the set has done before this one. Numbers or arrays."""
        pace = self.paces[compound_id(compound)]
        age, water = np.asarray(age, dtype=float), np.asarray(water, dtype=float)
        worn = pace.wear * age + pace.cliff * np.maximum(age - pace.life, 0.0) ** 2
        worn = worn * (1 - (1 - WET_WEAR) * np.minimum(water / WET_ROAD_MM, 1.0))
        return (self.base * wet_lap(compound, water) + self.fuel_cost * np.asarray(fuel)
                + pace.offset + pace.warm_up * (age < 1) + worn)

    def water_from_pace(self, compound, ratio: float) -> float:
        """mm of water that explain a lap of `ratio` times the dry lap time, for a driver who only has a stopwatch."""
        return float(np.interp(ratio, WET_LAPS[_tread(compound)], WATER_MM))


def _tread(compound) -> str:
    return {INTERMEDIATE: "intermediate", WET: "wet"}.get(compound_id(compound), "slick")


def wet_lap(compound, water):
    """Lap time as a share of a dry one with `water` mm on the road. Deeper than the table counts as its end."""
    return np.interp(water, WATER_MM, WET_LAPS[_tread(compound)])


def compound_id(compound) -> int:
    kind = COMPOUNDS.get(compound, compound)
    if kind not in COMPOUNDS.values():
        raise ValueError(f"unknown compound {compound!r}")
    return int(kind)


def fit_model(compound, age, fuel, seconds, start: StintModel = StintModel()) -> StintModel:
    """Least-squares fit to dry laps, one array entry per lap. Lives and the shape of the cliff stay as in `start`.

    Fuel falls as the tyres age, so one stint cannot tell them apart: mix stints with different fuel loads.
    """
    kind = np.array([compound_id(c) for c in np.atleast_1d(compound)])
    age, fuel, seconds = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (age, fuel, seconds))
    if not len(kind) == len(age) == len(fuel) == len(seconds) or not np.all(np.isfinite([age, fuel, seconds])):
        raise ValueError("compound, age, fuel and seconds need one finite value per lap")
    used = [k for k in SLICKS if np.any(kind == k)]
    if MEDIUM not in used or len(used) < len(set(kind.tolist())):
        raise ValueError("the fit needs dry compounds only, and the medium as reference")
    columns, known = [np.ones(len(age)), fuel], np.zeros(len(age))
    for k in used:
        on, pace = kind == k, start.paces[k]
        known += on * pace.cliff * np.maximum(age - pace.life, 0.0) ** 2
        columns += [on * (age < 1), on * age] + ([on * 1.0] if k != MEDIUM else [])
    table = np.column_stack(columns).astype(float)
    found, _, rank, _ = np.linalg.lstsq(table, seconds - known, rcond=None)
    if rank < table.shape[1]:
        raise ValueError("these laps cannot separate fuel, warm-up and wear: add stints with other fuel loads")
    rest, paces = list(found[2:]), list(start.paces)
    for k in used:
        warm_up, wear = rest.pop(0), rest.pop(0)
        offset = 0.0 if k == MEDIUM else rest.pop(0)
        paces[k] = replace(paces[k], warm_up=float(warm_up), wear=float(wear), offset=float(offset))
    return replace(start, base=float(found[0]), fuel_cost=float(found[1]), paces=tuple(paces))


class Plan(NamedTuple):
    time: float                  # s for all the laps, stops included
    compounds: tuple[int, ...]   # one per stint driven; tyres taken off before the next lap are not listed
    stops: tuple[int, ...]       # laps done when each stop is made; 0 is before the next lap


def legal(form: int, stops: int, min_stops: int = 0, two_compounds: bool = True) -> bool:
    """May the race end like this? `form` has one bit per dry compound used, and one for any treaded tyre [R 1]."""
    return stops >= min_stops and (not two_compounds or form >= TREADED or form.bit_count() >= 2)


def _form(compounds) -> int:
    form = 0
    for compound in compounds:
        form |= min(1 << compound_id(compound), TREADED)
    return form


class _Search:
    """Fastest way from each lap to the flag for a car about to fit new tyres, worked out from the last lap back.

    `best[i, form, n]` is the time from lap i on (without the stop that fits the tyres), with the tyres in `form`
    used before and n stops made. `choice` holds the compound and the length of the stint.
    """

    def __init__(self, model: StintModel, laps: int, pit_loss: float, water, compounds, min_stops: int,
                 two_compounds: bool):
        self.model, self.laps, self.pit_loss = model, laps, pit_loss
        self.water = np.broadcast_to(np.asarray(water, dtype=float), (laps,))
        self.fuel = model.fuel_per_lap * np.arange(laps, 0, -1)
        self.cap = min_stops  # more stops than this need not be told apart
        self.end = np.array([[0.0 if legal(form, n, min_stops, two_compounds) else np.inf
                              for n in range(self.cap + 1)] for form in range(FORMS)])
        self.best = np.full((laps, FORMS, self.cap + 1), np.inf)
        self.choice = np.zeros((laps, FORMS, self.cap + 1, 2), dtype=int)
        for i in range(laps - 1, -1, -1):
            for kind in compounds:
                self._try(i, kind)

    def _try(self, i: int, kind: int) -> None:
        """Fit `kind` at lap i, for every form and number of stops at once."""
        forms = np.arange(FORMS) | _form([kind])
        made = np.minimum(np.arange(self.cap + 1) + 1, self.cap)
        rest = self.pit_loss + self.best[i + 1:][:, forms][:, :, made]
        total = self.stint(i, kind, 0)[:, None, None] + np.concatenate([rest, self.end[forms][None]])
        length, time = np.argmin(total, axis=0) + 1, np.min(total, axis=0)
        better = time < self.best[i]
        self.best[i][better] = time[better]
        self.choice[i][better] = np.column_stack([np.full(better.sum(), kind), length[better]])

    def stint(self, i: int, kind: int, age: int) -> np.ndarray:
        """Time of stints of 1, 2, ... laps from lap i on, up to the flag."""
        ages = age + np.arange(self.laps - i)
        return np.cumsum(self.model.lap_time(kind, ages, self.fuel[i:], self.water[i:]))

    def after(self, i: int, form: int, n: int) -> np.ndarray:
        """Time still to come after stints of 1, 2, ... laps from lap i on: a stop and the rest, or the flag."""
        rest = self.pit_loss + self.best[i + 1:, form, min(n + 1, self.cap)]
        return np.append(rest, self.end[form, n])

    def plan(self, form: int) -> Plan:
        """A free choice of tyres at the start."""
        return self._follow(float(self.best[0, form, 0]), (), (), 0, form, 0)

    def stop_now(self, form: int, pit_loss: float | None = None) -> Plan:
        """`pit_loss`: of this stop, if it differs from that of the later ones."""
        n, loss = min(1, self.cap), self.pit_loss if pit_loss is None else pit_loss
        return self._follow(float(loss + self.best[0, form, n]), (), (0,), 0, form, n)

    def stay(self, kind: int, age: int, form: int) -> Plan:
        """At least one more lap on the tyres that are on the car."""
        total = self.stint(0, kind, age) + self.after(0, form, 0)
        k = int(np.argmin(total))
        stops = (k + 1,) if k + 1 < self.laps else ()
        return self._follow(float(total[k]), (kind,), stops, k + 1, form, min(1, self.cap))

    def _follow(self, time: float, compounds: tuple, stops: tuple, i: int, form: int, n: int) -> Plan:
        """Read the chosen stints back, from a car that fits new tyres at lap i."""
        while i < self.laps and np.isfinite(time):
            kind, length = (int(v) for v in self.choice[i, form, n])
            i, form, n = i + length, form | _form([kind]), min(n + 1, self.cap)
            compounds, stops = (*compounds, kind), (*stops, i) if i < self.laps else stops
        return Plan(time, compounds, stops)


def _whole(name: str, value, low: int) -> int:
    if not np.isfinite(value) or value != int(value) or value < low:
        raise ValueError(f"{name} must be a whole number of at least {low}, got {value}")
    return int(value)


def _search(model, laps, pit_loss, water, compounds, min_stops, two_compounds) -> _Search:
    laps, min_stops = _whole("laps", laps, 1), _whole("min_stops", min_stops, 0)
    water = np.asarray(water, dtype=float)
    if not (np.isfinite(pit_loss) and pit_loss >= 0):
        raise ValueError("pit_loss must be seconds, not below zero")
    if water.shape not in ((), (laps,)) or not np.all(np.isfinite(water)) or np.any(water < 0):
        raise ValueError("water must be one depth in mm, or one for each lap, not below zero")
    if compounds is None:  # treaded tyres would void the two-compound rule, so not on a dry road
        compounds = tuple(COMPOUNDS.values()) if np.any(water > 0) else SLICKS
    return _Search(model, laps, float(pit_loss), water, [compound_id(c) for c in compounds], min_stops, two_compounds)


def best_plan(model: StintModel, laps: int, pit_loss: float, *, compound=None, age: int = 0, used=(), water=0.0,
              compounds=None, min_stops: int = 0, two_compounds: bool = True, at_once: bool = True) -> Plan:
    """The fastest legal plan for `laps` laps. Every combination is covered, so nothing beats it in this model.

    `compound` and `age`: tyres on the car now (a stop before the next lap is then possible); None chooses the
    starting tyres freely. `used`: compounds raced earlier. `water`: mm, one number or one per lap.
    `compounds`: those that may be fitted; by default slicks, and all five if there is water. Monaco: `min_stops=2`.
    `at_once=False`: the tyres are only being chosen, so at least one lap is driven on them.
    """
    search = _search(model, laps, pit_loss, water, compounds, min_stops, two_compounds)
    if compound is None:
        plan = search.plan(_form(used))
    else:
        form, age = _form([*used, compound]), _whole("age", age, 0)
        plan = search.stay(compound_id(compound), age, form)
        if at_once:
            plan = min(plan, search.stop_now(form), key=lambda p: p.time)
    if not np.isfinite(plan.time):
        raise ValueError("no legal plan: too few laps or compounds for the tyre rules")
    return plan


@dataclass(frozen=True)
class Situation:
    """What the pit wall knows as the car nears the pit entry. `laps_left` does not count the lap being finished."""
    compound: int
    age: int                        # laps done by this set, the one being finished included
    laps_left: int
    pit_loss: float                 # s lost by a stop now, expected traffic included
    used: tuple[int, ...] = ()      # compounds raced before this set
    gap_ahead: float = np.inf       # s to the next car, inf for none
    gap_behind: float = np.inf
    ahead: tuple[int, int] | None = None  # (compound, age) of the car ahead; None: the same as ours
    water: float = 0.0              # mm on the racing line
    water_trend: float = 0.0        # mm a lap, + getting wetter
    min_stops: int = 0              # stops that the rules still ask for
    can_fit: tuple[int, ...] | None = None  # compounds of which a set is left; None: all
    pit_loss_later: float | None = None     # s lost by a stop in a later lap; None: the same

    def __post_init__(self):
        for name in ("compound", "used"):
            value = getattr(self, name)
            object.__setattr__(self, name, tuple(map(compound_id, value)) if name == "used" else compound_id(value))
        for name in ("age", "laps_left", "min_stops"):
            object.__setattr__(self, name, _whole(name, getattr(self, name), 0))
        if self.pit_loss_later is None:
            object.__setattr__(self, "pit_loss_later", self.pit_loss)
        if self.ahead is not None:
            object.__setattr__(self, "ahead", (compound_id(self.ahead[0]), _whole("age ahead", self.ahead[1], 0)))
        if not (self.gap_ahead >= 0 and self.gap_behind >= 0):  # also catches NaN
            raise ValueError("gaps must be seconds, not below zero")
        costs = self.pit_loss, self.pit_loss_later, self.water
        if not (np.isfinite([*costs, self.water_trend]).all() and min(costs) >= 0):
            raise ValueError("pit_loss and water must be finite and not below zero")

    def forecast(self) -> np.ndarray:
        """mm of water on each lap that is left: the trend goes on for a while, then stops."""
        return np.maximum(self.water + self.water_trend * np.minimum(np.arange(self.laps_left), FORECAST_LAPS), 0.0)

    @property
    def rule_met(self) -> bool:
        return legal(_form([*self.used, self.compound]), 0, self.min_stops)


class Decision(NamedTuple):
    compound: int | None  # None: stay out
    gain: float           # s that stopping now is better than staying out, the worth of a place included
    reason: str

    @property
    def pit(self) -> bool:
        return self.compound is not None


def decide(now: Situation, model: StintModel = StintModel(), place_worth: float = PLACE_WORTH) -> Decision:
    """Stay, or pit at the end of this lap and for which tyre."""
    if now.laps_left == 0:
        return Decision(None, -now.pit_loss, "the race is over")
    water, form = now.forecast(), _form([*now.used, now.compound])
    for rules in ((now.min_stops, True), (0, True)):  # too late for all the stops: at least use two compounds
        search = _search(model, now.laps_left, now.pit_loss_later, water, _choice(water, now.can_fit), *rules)
        stop, stay = search.stop_now(form, now.pit_loss), search.stay(now.compound, now.age, form)
        if np.isfinite(min(stop.time, stay.time)):
            break
    if not np.isfinite(stay.time):
        return Decision(stop.compounds[0], np.inf, "last chance to meet the tyre rules")
    gain, reason = stay.time - stop.time, "fastest to the flag"
    if stay.stops:  # a stop is due anyway, so the cars around may decide when
        worth, why = _place(now, model, stop.compounds[0], place_worth)
        if gain <= 0 < gain + worth:
            reason = why
        gain += worth
    if gain <= 0:
        return Decision(None, gain, "staying out is faster")
    if _form(stop.compounds[:1]) // TREADED != _form([now.compound]) // TREADED:
        reason = "the track suits other tyres"
    return Decision(stop.compounds[0], gain, reason)


def _choice(water: np.ndarray, can_fit: tuple[int, ...] | None) -> tuple[int, ...] | None:
    if can_fit is None:
        return None
    suited = tuple(COMPOUNDS.values()) if np.any(water > 0) else SLICKS
    return tuple(k for k in suited if k in can_fit) or can_fit or suited


def _place(now: Situation, model: StintModel, fresh: int, place_worth: float) -> tuple[float, str]:
    """Seconds that the cars around make an early stop worth: whoever stops first has one lap on new tyres."""
    fuel = model.fuel_per_lap * now.laps_left
    new = model.lap_time(fresh, 0, fuel, now.water)
    if now.gap_ahead < model.lap_time(*(now.ahead or (now.compound, now.age)), fuel, now.water) - new:
        return place_worth, "undercut the car ahead"
    if now.gap_behind < model.lap_time(now.compound, now.age, fuel, now.water) - new:
        return place_worth, "cover the car behind"
    return 0.0, ""


# --- for a learning strategist: one observation and one action a lap ------------------------------

ACTIONS = ("stay", *NAMES)
OBSERVATION = (*(f"on_{name}" for name in NAMES), "age", "laps_left", "share_left", "pit_loss", "gap_ahead",
               "gap_behind", "age_ahead", "water", "water_trend", "rule_met")


def observe(now: Situation, race_laps: int) -> np.ndarray:
    """The situation as len(OBSERVATION) numbers between -1 and 1. A missing car counts as 30 s away."""
    race_laps = _whole("race_laps", race_laps, 1)
    tyres = [float(now.compound == k) for k in COMPOUNDS.values()]
    age_ahead = now.age if now.ahead is None else now.ahead[1]
    rest = (now.age / 50, now.laps_left / 80, now.laps_left / race_laps, now.pit_loss / 40, now.gap_ahead / 30,
            now.gap_behind / 30, age_ahead / 50, now.water / WATER_MM[-1], now.water_trend / 0.2, now.rule_met)
    return np.clip(np.array([*tyres, *rest], dtype=np.float32), -1.0, 1.0)


def allowed(now: Situation) -> np.ndarray:
    """Which ACTIONS make sense now. Breaking the two-compound rule is not prevented: that is for the reward."""
    return np.array([True] + [now.laps_left > 0] * len(COMPOUNDS))


def decision_of(action: int) -> Decision:
    """The decision behind a number from ACTIONS."""
    if not 0 <= action < len(ACTIONS) or action != int(action):
        raise ValueError(f"action must be 0 to {len(ACTIONS) - 1}, got {action}")
    return Decision(None if action == 0 else int(action) - 1, 0.0, "chosen by the driver")


def action_of(decision: Decision) -> int:
    return 0 if decision.compound is None else decision.compound + 1
