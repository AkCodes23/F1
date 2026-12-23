"""Runs a race of race_event_log.py again up to t0 and prints the state of some cars until t1.

    uv run python tools/race_trace.py Silverstone 52 3 215 217.4 7,9 [--every 4] [--cars 16]
    uv run python tools/race_trace.py Spielberg 2 2 126 128 5,15 --lapping          laps are ignored: a seed of tools/lapping_study.py

`--cars` has to be that of the race that is traced, 16 unless race_event_log.py was told otherwise. Per car: place along and across the
road, speed, sideways speed, what it does [steer, pedal], path it is on (0 line, 1 left, 2 right) and the one it made way to, metres to
the braking point, blue flag, highest acceleration that rules allow, and whether it is out.
"""
from __future__ import annotations

import argparse

from f1sim.race.sessions import RealSimulator, field_of, new_entries


def arguments() -> argparse.Namespace:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, kind in (("track", str), ("laps", int), ("seed", int), ("t0", float), ("t1", float)):
        ask.add_argument(name, type=kind)
    ask.add_argument("watch", type=lambda text: [int(c) for c in text.split(",")], help="cars, such as 7,9")
    ask.add_argument("every", nargs="?", type=int, default=4, help="steps of 0.05 s between lines")
    ask.add_argument("--every", dest="every", type=int, default=argparse.SUPPRESS)
    ask.add_argument("--cars", type=int, default=16)
    ask.add_argument("--lapping", action="store_true")
    return ask.parse_args()


def opened(args: argparse.Namespace) -> tuple:
    if args.lapping:
        from lapping_study import field
        return field(args.track, args.seed)
    simulator = RealSimulator(field_of(new_entries(args.cars), args.seed))
    return simulator._open(args.track, list(range(args.cars)), args.laps, args.seed)


def state(race, control, drivers, actions, c: int) -> str:
    sim, pits, way = race.sim, race.pits, drivers.way
    side = int(way.side[c]) if way else 0
    return (f"c{c} s={sim.s[c]:7.1f} lat={sim.lateral[c]:5.2f} v={sim.v[c]:5.1f} vy={sim.vy[c]:5.2f} do=({actions[c, 0]:+.2f},{actions[c, 1]:+.2f})"
            f" path={drivers.expert.path[c]}/{side} brk={drivers._corners.ahead_of(sim.s[c])[0]:4.0f} most={drivers.expert.most_accel[c]:6.1f}"
            f" P{race.order.position[c]} L{race.laps_done[c]} blue={int(control.blue[c])} calm={int(drivers._calm[c])} hit={race.hits[c]}"
            f" pit={pits.calls[c]}{'i' if pits.inside[c] else ''}{' OUT' if race.out[c] else ''}")


def main() -> None:
    args = arguments()
    race, control, drivers = opened(args)
    steps = 0
    while race.t < args.t1 and not race.finished:
        actions = drivers.act()
        if race.t >= args.t0 and steps % args.every == 0:
            print(f"t={race.t:7.2f} st={control.state} " + " | ".join(state(race, control, drivers, actions, c) for c in args.watch), flush=True)
        race.step(actions)
        control.update()
        steps += 1


if __name__ == "__main__":
    main()
