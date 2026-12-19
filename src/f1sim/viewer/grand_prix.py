"""A whole race with everything simulated: python -m f1sim.viewer.grand_prix --laps 10

One car for each trained algorithm and one for the rules. --drive adds a car for you, --cars 22 fills the grid with
rule-based drivers instead. Pit stops, tyres, fuel, battery, set-ups, weather, ride height, damage, and race control with flags,
safety car and penalties. P turns the telemetry pages.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np

from f1sim.car.condition_params import ConditionParams
from f1sim.car.params import CARS
from f1sim.race.control import GREEN, ControlParams, RaceControl
from f1sim.race.models import ModelDrivers
from f1sim.race.race import Race
from f1sim.race.saving import Saving
from f1sim.race.telemetry import race_channels
from f1sim.sim.full import all_effects
from f1sim.sim.telemetry import Telemetry
from f1sim.sim.weather import Weather
from f1sim.track.road import load_road

from .field import TRAINED_CAR, Entrant, trained_field
from .liveries import LIVERIES, line_up
from .pages import COMPOUND_NAMES
from .session import KEEP_SAMPLES, KeyboardControl, Session

CAR = "f1-2025-calibrated"         # corrected against real laps; "f1-2025" is the one that drivers were trained with
FUEL_PER_KM, SPARE_KG = 0.34, 2.0  # kg; measured at Spielberg, and what is left at the flag [E]


class TowerRow(NamedTuple):
    """One line of the timing tower."""
    car: int
    place: int | None
    number: int
    code: str
    name: str
    gap: str
    tyre: str
    stops: int
    status: str  # racing, pit, out or finished


class RaceSession(Session):
    """`field`: who races, by default `cars` rule-based drivers. `player`: a further car, last on the grid, is driven by
    what `step` is given. `restart` runs the next race, with other luck, in a new simulation: read `sim` again afterwards."""

    def __init__(self, track: str, cars: int = 22, laps: int = 10, weather: Weather = Weather(), seed: int = 0,
                 log: Path | None = None, car: str = CAR, field: Sequence[Entrant] | None = None, player: bool = False):
        self.laps, self.weather, self.seed, self.log = laps, weather, seed, log
        teams = [f"{team.code} {team.numbers[k]}" for k in (0, 1) for team in LIVERIES]
        self.field = tuple(field) if field else tuple(Entrant(name) for name in teams[:cars])
        self._models = field is not None
        self.player = len(self.field) if player else None
        cars = len(self.field) + player
        if cars > len(teams):
            raise ValueError(f"at most {len(teams)} cars, with yours")
        self._badges = line_up(cars)
        self._open(track, cars, car)

    def _open(self, track: str, n_cars: int, car: str, names=None) -> None:
        self._car = car
        policies = [entrant.policy if track in entrant.tracks else None for entrant in self.field]
        self.labels = [entrant.name + (" (rules)" if entrant.policy and not policy else "")
                       for entrant, policy in zip(self.field, policies)] + ["You"] * (self.player is not None)
        self._names = [label.replace(" (rules)", "") for label in self.labels]
        self.race = Race(track, n_cars, self.laps, car, wearing=True, seed=self.seed, pits=True, fuel=_fuel(track, self.laps),
                         effects=all_effects(self.weather, self.seed))
        saving = Saving(self.race)
        # The rules drive behind a safety car: in a short race there would be little left to see of the models
        self.control = RaceControl(self.race, ControlParams(neutralise=not self._models))
        if self.player is not None:
            policies.append(None)
            self.race.pits.own_call[self.player] = True
        pace = np.array([entrant.pace for entrant in self.field] + [1.0] * (self.player is not None)) if self._models else None
        self.sim = self.race.sim
        self.drivers = ModelDrivers(self.race, self.control, policies, saving=saving, pace=pace, fast=True)
        self.keys = KeyboardControl()
        self.telemetry = Telemetry(self.sim, KEEP_SAMPLES, self.log, self._names,
                                   (*race_channels(self.race), *self.control.channels(), *saving.channels()))

    def restart(self) -> None:
        if self.race.t == 0:  # just opened, such as on another circuit
            return
        self.telemetry.close()
        self.seed += 1
        self._new_log(f"race{self.seed}")
        self._open(self.sim.names[0], self.sim.n_cars, self._car, self._names)

    def step(self, keys=frozenset(), axes: tuple[float, float] | None = None) -> None:
        """`keys` held by the player (left, right, throttle, brake), or `axes` of a gamepad: (steer, + to the left, pedal)."""
        if self.race.finished:
            return
        actions, me = self.drivers.act(), self.player
        if me is not None and np.isnan(self.race.finish_time[me]):  # after the flag the rules bring the car home
            actions[me] = self.keys.update(keys, self.sim.dt) if axes is None else np.clip(axes, -1, 1)
        self.race.step(actions)
        if me is not None and self.race.out[me] and not self.race.trouble.broken_down[me]:
            self.race.recover(me)
            self.keys = KeyboardControl()
        self.control.update()
        self.telemetry.record()

    @property
    def racing_line(self):
        """The line that the rules drive, for the painted guide."""
        return self.drivers.expert.plans[0].line

    @property
    def helped(self) -> np.ndarray:
        """Cars of models that the rules drive at this moment."""
        return self.drivers.helped

    @property
    def player_called(self) -> bool:
        return self.player is not None and bool(self.race.pits.calls[self.player] >= 0)

    def pit_request(self) -> None:
        """New tyres for the player at the next pit entry. Asking again takes it back."""
        if self.player is not None:
            self.race.pits.request(self.player)

    def message(self) -> str:
        """What race control said last, empty while the road is clear."""
        return self.control.messages[-1][1] if self.control.messages and self.control.state != GREEN else ""

    def standings(self) -> list[tuple[int, str]]:
        """(car, what to show about it) in race order."""
        return [(row.car, f"{row.place or '-'}  {row.name}   {row.gap}   {row.tyre}, stops {row.stops}") for row in self.tower()]

    def tower(self) -> list[TowerRow]:
        """The timing tower in race order, cars that are out at the end."""
        order = self.control.classification()
        return [self._row(place, c, order[0]) for place, c in enumerate(order, 1)]

    def _row(self, place: int, c: int, first: int) -> TowerRow:
        race, badge = self.race, self._badges[c]
        done = not np.isnan(race.finish_time[c])
        status = "out" if race.out[c] else "finished" if done else "pit" if race.pits.inside[c] else "racing"
        gap = {"out": "out", "pit": "pit"}.get(status) or (self._final_gap(c, first) if done else self._gap(c))
        return TowerRow(c, None if race.out[c] else place, badge["number"], badge["code"], self.labels[c], gap,
                        COMPOUND_NAMES[int(self.sim.condition.state.compound[c])], int(race.pits.stops[c]), status)

    def _gap(self, c: int) -> str:
        order = self.race.order
        return "leader" if order.position[c] == 1 else f"+{order.gap_leader_s[c]:.1f} s"

    def _final_gap(self, c: int, first: int) -> str:
        """A time only compares cars that drove as many laps."""
        laps, times = self.race.flag_laps, self.control.finish_time
        down = int(laps[first] - laps[c])
        if c == first:
            return f"{times[c]:.1f} s"
        return f"+{down} lap{'s' if down > 1 else ''}" if down else f"+{times[c] - times[first]:.1f} s"


def _fuel(track: str, laps: int) -> float:
    """kg for the race, and no more than the tank holds."""
    return min(FUEL_PER_KM * laps * load_road(track, CARS[CAR]).track.length / 1000 + SPARE_KG, ConditionParams().max_fuel)


def main() -> None:
    from .race import _check_track, _parser, _run  # opens the graphics library, which the session does not need
    parser = _parser("A race with everything simulated: one car for each trained algorithm, and the rules.")
    parser.set_defaults(car=None)
    parser.add_argument("--drive", action="store_true", help="add a car for you, on the corrected car")
    parser.add_argument("--cars", type=int, metavar="N", help="rule-based drivers instead of the trained models")
    parser.add_argument("--laps", type=int, default=10)
    parser.add_argument("--rain", type=float, default=0.0, metavar="MM", help="mm per hour")
    parser.add_argument("--wind", type=float, default=0.0, metavar="MPS", help="m/s")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.car = args.car or (CAR if args.drive or args.cars else TRAINED_CAR)
    if not CARS[args.car].dynamic:
        parser.error(f"a race needs the {CAR} car")
    most = 2 * len(LIVERIES) - args.drive
    if args.cars is not None and not 1 <= args.cars <= most or args.laps < 1:
        parser.error(f"--cars must be between 1 and {most}, --laps at least 1")
    _check_track(parser, args)
    weather = Weather(rain=args.rain, wind=args.wind, gusts=0.2 * args.wind)
    field = None if args.cars else trained_field()
    _run(args, RaceSession(args.track, args.cars or 0, args.laps, weather, args.seed, args.log, args.car, field, args.drive), "Race: ",
         "Tab: switch car    T: telemetry    P: next page    L: racing line    R: next race    Esc: quit")


if __name__ == "__main__":
    main()
