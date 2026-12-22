"""Where the rule-based driver loses time, alone on fresh tyres: its flying lap against its car's ideal lap and the real one.

    python tools/measure_driver.py Monza Silverstone --car f1-2025-calibrated [--laps 3] [--detail]

One line per circuit: laps in s, then what each step costs, in % of the ideal lap: the line it drives (at full grip), the
grip it plans with, and what it loses against that plan while driving. Per band of corner speed: time of ours over that of
the ideal and of the real lap. Then how it went: most metres beyond the white line, largest rear slip, spins, off.
"""
from __future__ import annotations

import argparse

import numpy as np

from f1sim.car.params import CARS, speed_profile
from f1sim.car.race_car import race_car
from f1sim.sim.batch import BatchSim
from f1sim.sim.dynamics import FORCE
from f1sim.sim.expert import ExpertDriver, _along
from f1sim.sim.limits import metres_beyond
from f1sim.sim.runoff import RunOff
from f1sim.track.road import load_road
from f1sim.validate_car import SPEED_BANDS, corner_pairs, ideal_on, real_of
from f1sim.validate_traces import Trace

SPIN = np.radians(15.0)


def drive(name: str, car, laps: int = 3):
    """Rows (t, s, v, lateral, beyond, slip front, slip rear, steer, pedal, ax, beside path) of every step, and lap times."""
    sim = BatchSim([name], 1, car, effects=[RunOff()])
    driver, rows, times = ExpertDriver(sim, fast=True), [], []
    while sim.laps[0] < laps and not sim.off[0] and sim.t[0] < 150 * laps:
        done, action = sim.laps[0], driver.act()
        sim.step(action)
        f = sim.force[0]
        rows.append((sim.t[0], sim.s[0], sim.v[0], sim.lateral[0], metres_beyond(sim)[0], f[FORCE["slip_front"]],
                     f[FORCE["slip_rear"]], action[0, 0], action[0, 1], f[FORCE["ax"]], driver.offset[0], sim.laps[0]))
        if sim.laps[0] > done:
            times.append(float(sim.last_lap[0]))
    return np.array(rows), times, bool(sim.off[0]), driver


def measure(name: str, car, laps: int, detail: bool) -> None:
    road, real = load_road(name, car), real_of(name)[0]
    ideal = ideal_on(name, car, 0.0)
    rows, times, off, driver = drive(name, car, laps)
    plan = driver.plans[0]
    flap = _along(road, plan.line, car)[1]
    line = speed_profile(plan.line, car, flap, _along(road, plan.line, car)[0])[2]
    planned = float(np.sum(2 * plan.line.length / len(plan.speed) / (plan.speed + np.roll(plan.speed, -1))))
    best = min(times[1:], default=np.nan)
    share = lambda x: 100 * x / ideal.lap_s
    print(f"{name:12} real {real.lap_s:6.2f} ideal {ideal.lap_s:6.2f} driven {best:6.2f} = ideal {share(best) - 100:+5.2f}%, real "
          f"{100 * best / real.lap_s - 100:+5.2f}% | line {share(line) - 100:+5.2f} grip {share(planned - line):+5.2f} driving "
          f"{share(best - planned):+5.2f} | beyond {rows[:, 4].max():+.2f} m, rear slip {np.degrees(np.abs(rows[:, 6]).max()):.1f}, "
          f"beside {np.abs(rows[200:, 10]).max():.2f} m{', OFF at s %.0f' % rows[-1, 1] if off else ''}", flush=True)
    if len(times) < 2:
        return
    lap = rows[(rows[:, 11] == 1)]
    trace = Trace(best, lap[:, 0], lap[:, 1], lap[:, 2], *[lap[:, 0]] * 8)
    keep = np.append(np.diff(trace.s) > 0, True)
    trace = Trace(best, lap[keep, 0], lap[keep, 1], lap[keep, 2], *[lap[keep, 0]] * 8)
    out = []
    ours, limit = corner_pairs(real, trace, road.track.length), corner_pairs(real, ideal, road.track.length)
    for band in SPEED_BANDS:
        a, b = (np.array(x[f"seconds, {band[2]} corners"]).reshape(-1, 2) for x in (ours, limit))
        if len(a):
            out.append(f"{band[2]} ({len(a)}) {100 * a[:, 1].sum() / b[:, 1].sum() - 100:+.1f}% / {100 * a[:, 1].sum() / a[:, 0].sum() - 100:+.1f}%")
    print("             corners, against ideal / real: " + ", ".join(out), flush=True)
    if detail:
        at = np.arange(0, road.track.length, 100.0)
        lost = lambda t, s: np.diff(np.interp(np.append(at, road.track.length), s, t))
        mine, its = lost(trace.t - trace.t[0], trace.s), lost(ideal.t, ideal.s)
        for i in np.argsort(its - mine)[:12]:
            here = (lap[:, 1] >= at[i]) & (lap[:, 1] < at[i] + 100)
            print(f"      s {at[i]:5.0f}: {mine[i] - its[i]:+.3f} s, v {lap[here, 2].min():.0f} (ideal {np.interp(at[i] + np.arange(100), ideal.s, ideal.v).min():.0f}), "
                  f"slip rear {np.degrees(np.abs(lap[here, 6]).max()):.1f} front {np.degrees(np.abs(lap[here, 5]).max()):.1f}, beside {np.abs(lap[here, 10]).max():.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("circuits", nargs="+")
    parser.add_argument("--car", default="f1-2025-calibrated", choices=[n for n, c in CARS.items() if c.dynamic])
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    for name in args.circuits:
        measure(name, race_car(args.car, name), args.laps, args.detail)


if __name__ == "__main__":
    main()
