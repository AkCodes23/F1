"""A whole season, one weekend at a time:

    python -m f1sim.season new --file seasons/first.json --laps 5        the trained models and the rules
    python -m f1sim.season new --file seasons/rules.json --cars 16       rule-based drivers, two to a team
    python -m f1sim.season new --file seasons/teams.json --teams         the eight teams, each with its own car (docs/TEAMS.md)
    python -m f1sim.season next --file seasons/first.json                qualifying and race of the next round
    python -m f1sim.season new --file seasons/parts.json --parts         counts and wears the parts of the power units
    python -m f1sim.season standings --file seasons/first.json

The file is written after each whole weekend. One that is interrupted is run again from its start.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from f1sim.race.components import Parts, Use, load_parts, parts_file, save_parts
from f1sim.race.points import RaceResult, Standing
from f1sim.race.season import Round, RoundResult, Season, load, save
from f1sim.race.sessions import FULL_FIELD, YEAR, RealSimulator, Simulator, field_of, new_entries, run_weekend
from f1sim.race.team_weekend import TeamSimulator

DEFAULT_LAPS = 5


def open_real(season: Season) -> Simulator:
    if season.teams:
        return TeamSimulator([entry.name for entry in season.entries])
    return RealSimulator(field_of(season.entries, season.seed))


def main(argv: Sequence[str] | None = None, open_simulator: Callable[[Season], Simulator] = open_real) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "new":
            _new(args)
        elif args.command == "next":
            _next(args, open_simulator)
        else:
            season = load(args.file)
            print(f"After {len(season.rounds)} of {len(season.calendar)} rounds")
            _print_standings(season)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m f1sim.season", description="A season, one weekend at a time.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("new", "begin a season"), ("next", "run the next weekend"), ("standings", "show the tables")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--file", type=Path, required=True, help="for example seasons/first.json")
        if name != "standings":
            command.add_argument("--laps", type=_count(1), default=DEFAULT_LAPS if name == "new" else None,
                                 help="of each race" if name == "new" else "for this round only")
        if name == "new":
            command.add_argument("--cars", type=_count(2, FULL_FIELD), help="rule-based drivers instead of the trained models")
            command.add_argument("--teams", action="store_true",
                                 help="16 drivers in the cars of eight teams, with practice, set-ups and a qualifying on a shared road")
            command.add_argument("--parts", action="store_true", help="limits, wear and grid penalties of power units")
            command.add_argument("--seed", type=_count(0), default=0)
    return parser


def _count(least: int, most: int | None = None) -> Callable[[str], int]:
    def whole(text: str) -> int:
        value = int(text)
        if value < least or most is not None and value > most:
            raise argparse.ArgumentTypeError(f"must be at least {least}" + (f" and at most {most}" if most else ""))
        return value
    return whole


def _new(args) -> None:
    if args.file.exists():
        raise ValueError(f"{args.file} exists already; choose another name")
    if args.teams and args.cars not in (None, FULL_FIELD):
        raise ValueError(f"the teams have {FULL_FIELD} cars")
    season = Season(YEAR, args.laps, args.seed, new_entries(FULL_FIELD if args.teams else args.cars), teams=args.teams)
    if args.parts:
        save_parts(Parts(len(season.entries)), parts_file(args.file))
    save(season, args.file)
    print(f"{args.file}: {len(season.entries)} drivers, {len(season.calendar)} rounds of {season.laps} laps")


def _next(args, open_simulator: Callable[[Season], Simulator]) -> None:
    season = load(args.file)
    event = season.next_round
    if event is None:
        raise ValueError("the season is over; see the standings")
    simulator, parts = open_simulator(season), None
    lost: dict[int, int] = {}
    if parts_file(args.file).exists():
        parts = load_parts(parts_file(args.file), [r.number for r in season.rounds])
        lost = _fit_parts(season, simulator, parts, event)
    done = run_weekend(simulator, event, season.team_of, args.laps or season.laps, season.seed,
                       say=lambda text: print(text, flush=True), year=season.year, penalties=lost)
    if load(args.file) != season:  # a weekend takes minutes
        raise ValueError(f"{args.file} changed in the meantime, so this weekend was not saved")
    season = season.record(done)
    if parts is not None:  # first: what the season does not have is dropped when it is read
        save_parts(parts.record(Use(event.number, event.sprint, simulator.stress, simulator.failed)), parts_file(args.file))
    save(season, args.file)
    _print_round(season, event, done)
    _print_standings(season)


def _fit_parts(season: Season, simulator: Simulator, parts: Parts, event: Round) -> dict[int, int]:
    """Puts the engines of this weekend in the cars. Returns the grid places lost."""
    fitted, lost = parts.before(event.number, event.sprint)
    simulator.engine_wear = tuple(f.engine_wear for f in fitted)
    for car, places in lost.items():
        print(f"{season.entries[car].name}: {places} places back on the grid for new parts")
    return lost


def _print_round(season: Season, event: Round, done: RoundResult) -> None:
    print(f"\nRound {event.number}, {event.name}, {event.track}\nGrid order: {', '.join(season.entries[c].name for c in done.qualifying)}")
    for result in done.results:
        _print_result(season, result)


def _print_result(season: Season, result: RaceResult) -> None:
    print(f"\n{'Sprint' if result.sprint else 'Race'}, {result.planned_laps} laps{', ended early' if result.stopped else ''}")
    done, places = dict(zip(result.order, result.laps)), result.places
    for car in result.ranked:
        print(f"{places.get(car, '-'):>3}  {season.entries[car].name:<14}{done[car]:>3} laps")


def _print_standings(season: Season) -> None:
    for title, table in (("Drivers", season.drivers()), ("Constructors", season.constructors())):
        print(f"\n{title}")
        for line in table:
            print(f"{line.position:>3}  {_name(season, line):<22}{line.points:>6g}")


def _name(season: Season, line: Standing) -> str:
    return season.entries[line.name].name if isinstance(line.name, int) else str(line.name)


if __name__ == "__main__":
    sys.exit(main())
