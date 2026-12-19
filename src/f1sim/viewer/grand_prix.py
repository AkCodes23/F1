"""Watch a whole race with everything simulated: python -m f1sim.viewer.grand_prix --track Monza --cars 22 --laps 10

Rule-based drivers, pit stops, tyres, fuel, battery, set-ups, weather and ride height. P turns the telemetry pages.
"""
from __future__ import annotations

from pathlib import Path

from f1sim.race.drivers import RaceDrivers
from f1sim.race.race import Race
from f1sim.race.saving import Saving
from f1sim.race.telemetry import race_channels
from f1sim.sim.garage import Garage
from f1sim.sim.power_unit import PowerUnit
from f1sim.sim.ride import Ride
from f1sim.sim.telemetry import Telemetry
from f1sim.sim.weather import Sky, Weather

from .liveries import LIVERIES
from .pages import COMPOUND_NAMES
from .session import KEEP_SAMPLES, Session

CAR = "f1-2025"


class RaceSession(Session):
    """`restart` runs the next race, with other luck, in a new simulation: read `sim` again afterwards."""

    def __init__(self, track: str, cars: int = 22, laps: int = 10, weather: Weather = Weather(), seed: int = 0,
                 log: Path | None = None):
        self.laps, self.weather, self.seed, self.log = laps, weather, seed, log
        self.labels = [f"{team.code} {team.numbers[k]}" for k in (0, 1) for team in LIVERIES][:cars]
        self._open(track, cars, CAR)

    def _open(self, track: str, n_cars: int, car, names=None) -> None:
        self._names = names or self.labels
        effects = [Garage(), Sky(self.weather, seed=self.seed), PowerUnit(), Ride()]
        self.race = Race(track, n_cars, self.laps, CAR, wearing=True, seed=self.seed, pits=True, effects=effects)
        saving = Saving(self.race)
        self.sim, self.drivers = self.race.sim, RaceDrivers(self.race, saving=saving)
        self.telemetry = Telemetry(self.sim, KEEP_SAMPLES, self.log, self._names,
                                   (*race_channels(self.race), *saving.channels()))

    def restart(self) -> None:
        if self.race.t == 0:  # just opened, such as on another circuit
            return
        self.telemetry.close()
        self.seed += 1
        self._new_log(f"race{self.seed}")
        self._open(self.sim.names[0], self.sim.n_cars, CAR, self._names)

    def step(self) -> None:
        if self.race.finished:
            return
        self.race.step(self.drivers.act())
        self.telemetry.record()

    def standings(self) -> list[tuple[int, str]]:
        """(car, what to show about it) in race order."""
        return [(c, self._row(place, c)) for place, c in enumerate(self.race.result(), 1)]

    def _row(self, place: int, c: int) -> str:
        race, order = self.race, self.race.order
        if race.out[c]:
            return f"-  {self.labels[c]}   out"
        gap = "pit" if race.pits.inside[c] else "leader" if order.position[c] == 1 else f"+{order.gap_leader_s[c]:.1f} s"
        tyre = COMPOUND_NAMES[int(self.sim.condition.state.compound[c])]
        return f"{place}  {self.labels[c]}   {gap}   {tyre}, stops {race.pits.stops[c]}"


def main() -> None:
    from .race import _check_track, _parser, _run  # opens the graphics library, which the session does not need
    parser = _parser("Watch a race with everything simulated.")
    parser.set_defaults(car=CAR)
    parser.add_argument("--cars", type=int, default=22)
    parser.add_argument("--laps", type=int, default=10)
    parser.add_argument("--rain", type=float, default=0.0, metavar="MM", help="mm per hour")
    parser.add_argument("--wind", type=float, default=0.0, metavar="MPS", help="m/s")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.car != CAR:
        parser.error(f"a race needs the {CAR} car")
    if not 1 <= args.cars <= 2 * len(LIVERIES) or args.laps < 1:
        parser.error(f"--cars must be between 1 and {2 * len(LIVERIES)}, --laps at least 1")
    _check_track(parser, args)
    weather = Weather(rain=args.rain, wind=args.wind, gusts=0.2 * args.wind)
    _run(args, RaceSession(args.track, args.cars, args.laps, weather, args.seed, args.log), "Race: ",
         "Tab: switch car    T: telemetry    P: next page    L: racing line    R: next race    Esc: quit")


if __name__ == "__main__":
    main()
