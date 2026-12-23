"""A whole race with everything simulated: python -m f1sim.viewer.grand_prix --laps 10

One car for each trained algorithm and one for the rules. --drive adds a car for you, --cars 16 fills the grid with
rule-based drivers instead. G takes the wheel of the car you follow, at any moment, and gives it back. V chooses the
weather, E the use of your battery, J how much help you get with pedals and steering, Enter a pause, Y shows the season, K shows the last pit stop again, P turns the telemetry pages. Pit stops, tyres, fuel,
battery, set-ups, weather, ride height, damage, and race control with flags, safety car and penalties. A table of all
stops goes to out/pit_stops.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np

from f1sim.car.params import CARS
from f1sim.car.race_car import CORRECTED
from f1sim.race.control import GREEN, ControlParams
from f1sim.race.field import mixed_field
from f1sim.race.full_race import full_race
from f1sim.race.grid import CARS as MOST_CARS
from f1sim.race.models import ModelDrivers
from f1sim.race.red_flag import race_control
from f1sim.race.saving import Saving
from f1sim.race.season import SEASON_FILE
from f1sim.race.stop_log import write_stops
from f1sim.race.telemetry import race_channels
from f1sim.race.time_gaps import TimeGaps
from f1sim.sim.climate import RoadHeat
from f1sim.sim.cooling import Cooling
from f1sim.sim.forecast import Forecast
from f1sim.sim.motor_2026 import Motor2026
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.telemetry import Channel, Telemetry
from f1sim.sim.weather import Sky, Weather
from f1sim.sim.wheels import Wheels

from .driving_help import FADE_S, STANDARD, Hands, after
from .field import Entrant, trained_field
from .liveries import line_up
from .pages import COMPOUND_NAMES
from .session import KEEP_SAMPLES, Session
from .timing import clock

CAR = CORRECTED         # corrected against real laps; "f1-2025" is the one that drivers were trained with

ROLLING_MPS = 5.0       # a car taken over while it is faster than this keeps its driver until the person presses a key
BATTERY_MODES = ("race", "deploy", "harvest")  # that a player chooses from
DIRTY_AIR_TEMP_C = 35.0  # intake-air rise in full wake [E], matching sim/full.py


def _apply_realism(sim, split_yaw: bool, dirty_air_heating: bool) -> None:
    """Enable opt-in Wheels/Cooling realism flags on this session without changing full_race defaults."""
    for effect in sim.effects:
        if split_yaw and isinstance(effect, Wheels):
            effect.params = replace(effect.params, split_yaw=True)
        elif dirty_air_heating and isinstance(effect, Cooling):
            effect.params = replace(effect.params, dirty_air_temp=DIRTY_AIR_TEMP_C)


def _mguh_direct_channels(sim) -> tuple[Channel, ...]:
    """Expose direct MGU-H feed when the wearing/condition model is active."""
    if sim.condition is None:
        return ()
    return (Channel("mguh_direct_power", "ERS", "kW", "from the exhaust turbine straight to the motor",
                    lambda p: p.sim.condition.outputs.mguh_direct_power / 1e3),)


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
    ahead: str = ""              # time to the car ahead
    closing: float = np.nan      # s that this time changed over the last kilometre, negative when it shrinks
    last: str = "-"
    best: str = "-"
    age: int = 0                 # laps on these tyres
    gained: int = 0              # places since the start
    fastest: bool = False        # holds the fastest lap of the race
    personal_best: bool = False  # the last lap was the car's best
    drs: bool = False            # may open the flap in the next zone


class RaceSession(Session):
    """`field`: who races, by default `cars` rule-based drivers. `player`: a further car, last on the grid, is driven by
    what `step` is given. `take_over` puts the player in any car. `restart` runs the next race, with other luck, in a new simulation: read `sim` again afterwards."""

    stop_log: Path | None = None    # folder for a table of all pit stops
    help_level = STANDARD           # of driving_help.LEVELS, for the player alone

    def __init__(self, track: str, cars: int = 16, laps: int = 10, weather: Weather | None = None, seed: int = 0,
                 log: Path | None = None, car: str = CAR, field: Sequence[Entrant] | None = None, player: bool = False,
                 split_yaw: bool = False, dirty_air_heating: bool = False, aggressive: bool = False):
        self.laps, self.weather, self.seed, self.log = laps, weather, seed, log
        self.split_yaw, self.dirty_air_heating = split_yaw, dirty_air_heating
        self.aggressive = aggressive
        self.field = tuple(field) if field else tuple(Entrant(f"Rules {k}") for k in range(1, cars + 1))
        self._models = field is not None
        self._further = player
        self.player = len(self.field) if player else None
        cars = len(self.field) + player
        if cars > MOST_CARS:
            raise ValueError(f"at most {MOST_CARS} cars, with yours")
        self._badges = line_up(cars)
        self._open(track, cars, car)

    def _open(self, track: str, n_cars: int, car: str, _names=None) -> None:
        self._car = car
        policies = [entrant.policy if track in entrant.tracks else None for entrant in self.field]
        self.labels = [entrant.name + (" (rules)" if entrant.policy and not policy else "")
                       for entrant, policy in zip(self.field, policies)] + ["Your car"] * self._further
        self._names = [label.replace(" (rules)", "") for label in self.labels]
        self.race, self.control, self.drivers = self._start(track, n_cars, car, policies + [None] * self._further)
        saving = self.drivers.saving
        self._unit = next(e for e in self.race.sim.effects if isinstance(e, PowerUnit))
        self._battery = self._unit.mode(0)[1]  # how the car's own driver uses it
        sky = next(e for e in self.race.sim.effects if isinstance(e, Sky))
        self.forecast = Forecast(sky, sky.weather if any(isinstance(e, RoadHeat) for e in self.race.sim.effects) else None)
        self.sim = self.race.sim
        self.gaps = TimeGaps(self.race.distance, self.laps * self.sim.tracks[0].length)
        self._started = self.race.order.position.copy()
        self._logged, self._began = 0, datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.keys, self._mine = Hands(), 1.0
        self.telemetry = Telemetry(self.sim, KEEP_SAMPLES, self.log, self._names,
                                   (*race_channels(self.race), *self.control.channels(), *saving.channels(),
                                    *_mguh_direct_channels(self.sim)))
        self._opened_at = self.race.t  # below zero while the lights of a start are still to come

    def _start(self, track: str, n_cars: int, car: str, policies: list) -> tuple:
        """(race, control, drivers) of a new race; season_race.py starts the race of a weekend here."""
        race = full_race(track, n_cars, self.laps, car, self.weather, self.seed)
        _apply_realism(race.sim, self.split_yaw, self.dirty_air_heating)
        saving = Saving(race)
        # Short model fields skip safety cars; full 8+ car grids run full flags, VSC, safety car, and red flags
        control = race_control(race, ControlParams(neutralise=not self._models or len(self.field) >= 8))
        if self.player is not None:
            race.pits.own_call[self.player] = True
        pace = np.array([entrant.pace for entrant in self.field] + [1.0] * self._further) if self._models else None
        driver_opts = {"aggressive": True} if self.aggressive else {}
        return race, control, ModelDrivers(race, control, policies, saving=saving, pace=pace, fast=True, **driver_opts)

    def _same_car(self) -> str:
        return self._car  # the name: its wings are chosen again for each circuit

    def restart(self) -> None:
        if self.race.t <= self._opened_at:  # just opened, such as on another circuit
            return
        self.telemetry.close()
        self.seed += 1
        self._new_log(f"race{self.seed}")
        self._open(self.sim.names[0], self.sim.n_cars, self._car, self._names)

    def take_over(self, c: int) -> bool:
        """The player drives car `c` from now on, in place of its driver. False if it no longer races. While it rolls its driver
        carries on until the player presses a key, and goes over to them in FADE_S."""
        if self.race.out[c] or not np.isnan(self.race.finish_time[c]):
            return False
        self.hand_back()
        self._battery = "race" if self.drivers.boost.on[c] else self._unit.mode(c)[1]  # not that of an attack
        self.player, self.race.pits.own_call[c] = c, True
        self.keys, self._mine = Hands(self.sim.last_steer[c], self.sim.last_pedal[c]), 0.0 if self.sim.v[c] > ROLLING_MPS else 1.0
        return True

    def hand_back(self) -> None:
        """The car's own driver, or the rules where it has none, carries on from here. A call for new tyres stands."""
        if self.player is not None:
            self.race.pits.own_call[self.player] = False
            self.drivers.boost.leave(self.player, by_hand=False)
            self._unit.set_mode(self.player, ers=self._battery)
            self.player = None

    @property
    def at_the_wheel(self) -> bool:
        """A person drives, and their race is not over."""
        return self.player is not None and bool(np.isnan(self.race.finish_time[self.player]))

    @property
    def waits_for_player(self) -> bool:
        """The car was taken over, and its driver holds it until the first key."""
        return self.at_the_wheel and self._mine == 0.0

    def next_help(self) -> str:
        self.help_level = after(self.help_level)
        return self.help_level

    def _by_hand(self, me: int, driver: np.ndarray, keys, axes) -> np.ndarray:
        """What the player does with the car, or what is left of its `driver` just after it was taken over."""
        if self._mine == 0.0 and not keys and axes is None:
            self.keys = Hands(driver[0], driver[1])
            return driver
        self.drivers.boost.leave(me, by_hand=True)
        asked = np.array(self.keys.drive(keys, axes, self.sim, me, float(self.drivers.felt[me]), self.help_level))
        self._mine = min(self._mine + self.sim.dt / FADE_S, 1.0)
        return asked if self._mine == 1.0 else driver + self._mine * (asked - driver)

    def next_battery_mode(self) -> str | None:
        """The player's next choice of how to use the battery; None while nobody drives, and in the car of 2026, whose motor has no modes."""
        if self.player is None or any(isinstance(e, Motor2026) for e in self.sim.effects):
            return None
        self.drivers.boost.leave(self.player, by_hand=True)
        now = self._unit.mode(self.player)[1]
        chosen = BATTERY_MODES[(BATTERY_MODES.index(now) + 1) % len(BATTERY_MODES)] if now in BATTERY_MODES else BATTERY_MODES[0]
        self._unit.set_mode(self.player, ers=chosen)
        return chosen

    def pick_weather(self, sky: str | None = None, wind: str | None = None) -> None:
        """One of forecast.SKIES or WINDS, or both. It comes on slowly. The next race starts in the first weather again."""
        self.forecast.pick(self.race.t, sky, wind)

    def step(self, keys=frozenset(), axes: tuple[float, float] | None = None) -> None:
        """`keys` held by the player (left, right, throttle, brake), or `axes` of a gamepad: (steer, + to the left, pedal)."""
        if self.race.finished:
            return
        self.forecast.update(self.race.t)
        actions, me = self.drivers.act(), self.player
        if me is not None and np.isnan(self.race.finish_time[me]):  # after the flag the rules bring the car home
            actions[me] = self._by_hand(me, actions[me].copy(), keys, axes)
        self.race.step(self.drivers.launched(actions, me))
        self.gaps.update(self.race.distance, self.race.t)
        if me is not None and self.race.out[me] and not self.race.trouble.broken_down[me]:
            self.race.recover(me)
            self.keys, self._mine = Hands(), 1.0
        self.control.update()
        self.telemetry.record()
        self._log_stops()

    def _log_stops(self) -> None:
        stops = self.race.pits.boxes.records if self.race.pits is not None and self.race.pits.boxes else []
        if self.stop_log and len(stops) > self._logged:
            self._logged = len(stops)
            write_stops(self.stop_log / f"{self.sim.names[0]}_{self._began}.csv", stops, self.labels)

    @property
    def racing_line(self):
        """The line that the rules drive, for the painted guide."""
        return self.drivers.expert.plans[0].line

    @property
    def helped(self) -> np.ndarray:
        """Cars of models that the rules drive at this moment."""
        return self.drivers.helped & (np.arange(self.sim.n_cars) != (-1 if self.player is None else self.player))

    @property
    def player_called(self) -> bool:
        return self.player is not None and bool(self.race.pits.calls[self.player] >= 0)

    def pit_request(self) -> None:
        """New tyres for the player at the next pit entry. Asking again takes it back."""
        if self.player is not None:
            self.race.pits.request(self.player)

    def message(self) -> str:
        """The lights of a start, else what race control said last; empty while the road is clear."""
        lights = self.race.starts.lights if self.race.starts else 0
        if lights:
            return f"{lights} OF 5 LIGHTS"
        return self.control.messages[-1][1] if self.control.messages and self.control.state != GREEN else ""

    def radio_line(self, c: int) -> str:
        """What the pit wall tells car `c` at this moment."""
        return self.drivers.radio.line(c) if self.drivers.radio else ""

    def standings(self) -> list[tuple[int, str]]:
        """(car, what to show about it) in race order."""
        return [(row.car, f"{row.place or '-'}  {row.name}   {row.gap}   {row.tyre}, stops {row.stops}") for row in self.tower()]

    def tower(self) -> list[TowerRow]:
        """The timing tower in race order, cars that are out at the end."""
        order = self.control.classification()
        return [self._row(place, c, order[0], order[max(place - 2, 0)]) for place, c in enumerate(order, 1)]

    def _row(self, place: int, c: int, first: int, ahead: int) -> TowerRow:
        race, badge = self.race, self._badges[c]
        done = not np.isnan(race.finish_time[c])
        status = "out" if race.out[c] else "finished" if done else "pit" if race.pits.inside[c] else "racing"
        gap = {"out": "out", "pit": "pit"}.get(status) or (self._final_gap(c, first) if done else self._gap(c))
        return TowerRow(c, None if race.out[c] else place, badge["number"], badge["code"], "You" if c == self.player else self.labels[c], gap,
                        COMPOUND_NAMES[int(self.sim.condition.state.compound[c])], int(race.pits.stops[c]), status,
                        gap if c == first or done else self._time_to(c, ahead), self.gaps.change(c, ahead) if c != ahead else np.nan,
                        age=int(self.sim.condition.state.tyre_laps[c]), gained=0 if race.out[c] else int(self._started[c]) - place,
                        drs=bool(race.eligible[c].any()), **self._laps_of(c))

    def _laps_of(self, c: int) -> dict:
        last, best = self.sim.last_lap[c], self.race.best_lap
        return {"last": clock(last), "best": clock(best[c]), "personal_best": bool(last == best[c]),
                "fastest": bool(best[c] == np.nanmin(best)) if not np.isnan(best).all() else False}

    def _gap(self, c: int) -> str:
        order = self.race.order
        if order.position[c] == 1:
            return "leader"
        return f"+{self._seconds(c, int(np.flatnonzero(order.position == 1)[0]), order.gap_leader_s[c]):.1f} s"

    def _time_to(self, c: int, ahead: int) -> str:
        """To the car one place ahead; in laps when it has lapped this one."""
        metres = self.race.distance[ahead] - self.race.distance[c]
        down = int(metres // self.sim.tracks[0].length)
        if down > 0:
            return f"+{down} lap{'s' if down > 1 else ''}"
        return f"+{self._seconds(c, ahead, self.race.order.gap_ahead_s[c]):.3f}"

    def _seconds(self, c: int, ahead: int, rough: float) -> float:
        """Timed at the same place; until both have passed one, metres over speed."""
        timed = self.gaps.between(c, ahead)
        return rough if np.isnan(timed) else timed

    def _final_gap(self, c: int, first: int) -> str:
        """A time only compares cars that drove as many laps."""
        laps, times = self.race.flag_laps, self.control.finish_time
        down = int(laps[first] - laps[c])
        if c == first:
            return f"{times[c]:.1f} s"
        return f"+{down} lap{'s' if down > 1 else ''}" if down else f"+{times[c] - times[first]:.1f} s"


def _print_mixed_lineup(field: Sequence[Entrant]) -> None:
    """Print each grid slot and the algorithm or rules driver assigned to it."""
    print("Mixed grid lineup:")
    for pos, entrant in enumerate(field, 1):
        kind = "model" if entrant.policy is not None else "rules"
        print(f"  P{pos:02d}: {entrant.name} ({kind}, pace={entrant.pace:.3f}, car={entrant.car})")


def _run_season(parser, args) -> None:
    """The window with the next Grand Prix of a season, and yours the last car on the entry list with --drive."""
    from .launch import run
    from .season_race import SeasonRace, open_season
    try:
        open_season(args.season, args.laps, args.cars, args.seed)
        print("The sessions before the race come first. That takes minutes at a circuit where nobody has practised yet.")
        session = SeasonRace(args.season, args.log)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.track, args.car = session.sim.names[0], session._car
    if args.drive:
        session.take_over(session.sim.n_cars - 1)
    run(args, session, "", "")


def main() -> None:
    from .launch import check_track, parser as options, run  # opens the graphics library, which the session does not need
    parser = options("A race with everything simulated: one car for each trained algorithm, and the rules.")
    parser.set_defaults(car=None)
    parser.add_argument("--drive", action="store_true", help="add a car for you, on the corrected car")
    parser.add_argument("--cars", type=int, metavar="N", help="rule-based drivers instead of the trained models")
    parser.add_argument("--laps", type=int, default=10)
    parser.add_argument("--rain", type=float, default=0.0, metavar="MM", help="mm per hour")
    parser.add_argument("--water", type=float, default=0.0, metavar="MM", help="mm of water on the road at the start")
    parser.add_argument("--wind", type=float, default=0.0, metavar="MPS", help="m/s")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-yaw", action="store_true", help="enable asymmetric left/right grip yaw torque")
    parser.add_argument("--dirty-air-heating", action="store_true", help="enable dirty-air intake heating")
    parser.add_argument("--mixed", action="store_true", help="fill the grid with different trained algorithms")
    parser.add_argument("--aggressive", action="store_true", help="pass aggressive=True to ModelDrivers")
    parser.add_argument("--season", type=Path, nargs="?", const=SEASON_FILE, metavar="FILE",
                        help=f"the next round of a season, by default {SEASON_FILE}; begun with --cars and --laps if there is none")
    args = parser.parse_args()
    if args.season:
        _run_season(parser, args)
        return
    field = mixed_field(args.cars or 16) if args.mixed else (None if args.cars else trained_field())
    args.car = args.car or (CAR if args.drive or (args.cars and not args.mixed) else field[0].car)
    if not CARS[args.car].dynamic:
        parser.error(f"a race needs the {CAR} car")
    most = MOST_CARS - args.drive
    if args.cars is not None and not 1 <= args.cars <= most or args.laps < 1:
        parser.error(f"--cars must be between 1 and {most}, --laps at least 1")
    check_track(parser, args)
    if args.mixed:
        _print_mixed_lineup(field)
    asked = args.rain or args.water or args.wind
    weather = Weather(rain=args.rain, water=args.water, wind=args.wind, gusts=0.2 * args.wind) if asked else None  # the circuit's
    session = RaceSession(args.track, args.cars or 0, args.laps, weather, args.seed, args.log, args.car, field,
                          args.drive, split_yaw=args.split_yaw, dirty_air_heating=args.dirty_air_heating,
                          aggressive=args.aggressive)
    session.stop_log = Path("out/pit_stops")
    run(args, session, "Race: ",
         "Tab: switch car    T: telemetry    P: next page    G: drive this car    R: next race    Esc: quit")


if __name__ == "__main__":
    main()
