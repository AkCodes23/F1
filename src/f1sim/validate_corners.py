"""Compare a simulated lap with the fastest real qualifying lap corner by corner, and the two drivers' inputs.

    python -m f1sim.validate_corners [circuit ...]                  the car's ideal lap (no driver)
    python -m f1sim.validate_corners --car f1-2025-calibrated       the same as in f1sim.realism: circuit wings, fastest line
    python -m f1sim.validate_corners Monza --driver expert          the hand-built driver
    python -m f1sim.validate_corners Monza --model runs/x/best.zip  a trained driver
    python -m f1sim.validate_corners Monza --table folder/car1.csv  a recorded telemetry file

The real data (OpenF1) has about 4 samples a second, brakes only as on or off, and no steering angle. So:
  * the simulated lap is looked at only at the places where the real one was sampled, or it would look sharper;
  * every figure carries its resolution, and a difference smaller than that is not reported;
  * steering is an ESTIMATE from the driven path, made the same way for both. It ignores tyre slip.
Places are metres along the centreline, so laps of different length line up. Corners are numbered in driving
order; these are not the official turn numbers. Numbers marked [E] are estimates, [M] measured, [P] physics.

`--line`: "f1-2025" was fitted on the line of least curvature, 0.7 m from the white lines, with one set of wings, and is judged there.
The corrected car was fitted on the fastest line, up to the white lines, and races with the wings of the circuit, so that is its
default. `--line curvature` gives it the old way: 82.74 s at Monza instead of 78.15, see docs/CALIBRATION.md, "Which ideal lap".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from f1sim.car.params import CARS
from f1sim.car.race_car import CORRECTED, race_car
from f1sim.track.road import circuits, load_road
from f1sim.validate import CORNER_WINDOW_M, FITTED_ON, corners
from f1sim.validate_car import limit_lap
from f1sim.validate_traces import NoLap, Trace, drive, flying_lap, ideal_trace, looped, real_trace, seen_like

GRID_M = 2.0
GATE_M = 100.0           # a corner is timed from this far before its slowest point to this far after [E]
FULL, LIFTED, CLOSED = 95.0, 80.0, 5.0  # throttle in %: counts as full, as a lift, as closed [E]
SPEED_STEP_KMH = 1.0     # the real speed comes in whole km/h [M]
LEAST_TIME_S = 0.05      # no corner time is trusted further than this [E]
STEER_SMOOTH_M = 15.0    # the path is smoothed this much; real samples are up to 25 m apart [E]
WORST_SHOWN = 10
HEADS = ("slowest", "apex", "braking", "entry", "full thr", "exit", "gear", "line")  # columns after the time
UNITS = {"time_s": "s", "slowest_kmh": "km/h", "slowest_m": "m", "braking_m": "m", "entry_kmh": "km/h",
         "full_throttle_m": "m", "exit_kmh": "km/h", "gear": "", "line_m": "m"}


# ------------------------------------------------------------------ comparing

def versus(real: float | None, ours: float | None, resolution: float) -> dict:
    """Both values, and their difference (ours - real) only where the real data can show it."""
    known = [None if x is None or np.isnan(x) else round(float(x), 3) for x in (real, ours)]
    if None in known:
        verdict, difference = "missing", None
    else:
        difference = round(float(ours - real), 3)
        verdict = "differs" if abs(ours - real) > resolution + 1e-9 else "within resolution"
    return {"real": known[0], "ours": known[1], "difference": difference if verdict == "differs" else None,
            "resolution": round(float(resolution), 3), "verdict": verdict}


def corner_events(loop: Trace, place: float, before: float, after: float, gates: tuple[float, float],
                  error: float) -> dict[str, tuple]:
    """(value, resolution) of what happens in one corner; places count from `place`, - is before it.

    `before` and `after` are the neighbouring corners. Entry speed is the highest on the way in. Exit speed is
    taken at the second gate, the same place for both laps.
    """
    s, v = loop.s, loop.v
    near = np.flatnonzero((s >= max(gates[0], place - CORNER_WINDOW_M)) & (s <= min(gates[1], place + CORNER_WINDOW_M)))
    low = near[v[near].argmin()] if len(near) else int(np.abs(s - place).argmin())
    first = min(np.searchsorted(s, before), low)
    peak = first + v[first:low + 1].argmax()
    braking = peak + np.flatnonzero(loop.brake[peak:low + 1])
    full = low + np.flatnonzero(loop.throttle[low:np.searchsorted(s, after)] >= FULL)

    def switched(at):  # somewhere between two samples
        return (0.5 * (s[at[0] - 1] + s[at[0]]) - place, np.hypot(s[at[0]] - s[at[0] - 1], error)) if len(at) else (None, 0.0)

    def turning(i):  # a peak or dip between samples is missed by at most a quarter of the step to the next ones [P]
        return 3.6 * v[i], max(SPEED_STEP_KMH, 3.6 * (abs(v[i + 1] - v[i]) + abs(v[i - 1] - v[i])) / 8)

    start, end = np.interp(gates, s, loop.t)
    speed_in, speed_out = np.interp(gates, s, v)
    around = np.interp([gates[1] - error, gates[1] + error], s, v)
    return {"time_s": (end - start, max(LEAST_TIME_S, 2 * error / (speed_in + speed_out))),
            "slowest_kmh": turning(low),
            "slowest_m": (s[low] - place, np.hypot(0.5 * (s[low + 1] - s[low - 1]), error)),
            "braking_m": switched(braking), "entry_kmh": turning(peak), "full_throttle_m": switched(full),
            "exit_kmh": (3.6 * speed_out, max(SPEED_STEP_KMH, 1.8 * abs(around[1] - around[0]))),
            "gear": (loop.gear[low], 0.5),
            "line_m": (np.interp(place, s, loop.offset), loop.line_error)}


def compare_corners(real: Trace, seen: Trace, length: float) -> list[dict]:
    """One entry per corner of the real lap, the worst first (by time, then by slowest speed)."""
    grid = np.arange(int(length / GRID_M)) * length / int(length / GRID_M)
    places = grid[corners(grid / length, np.interp(grid, real.s, real.v, period=length), length)]
    loops, rows = (looped(real, length), looped(seen, length)), []
    for i, place in enumerate(places):
        before = places[i - 1] - length * (i == 0)
        after = places[(i + 1) % len(places)] + length * (i == len(places) - 1)
        gates = max(place - GATE_M, 0.5 * (before + place)), min(place + GATE_M, 0.5 * (place + after))
        theirs, ours = (corner_events(loop, place, before, after, gates, real.place_error) for loop in loops)
        inside = (loops[0].s >= gates[0] - GATE_M) & (loops[0].s <= gates[1])
        rows.append({"corner": i + 1, "at_m": round(float(place)), "gates_m": [round(float(g - place)) for g in gates],
                     "largest_gap_s": round(float(np.diff(loops[0].t[inside]).max(initial=0.0)), 2),
                     **{k: versus(theirs[k][0], ours[k][0], max(theirs[k][1], ours[k][1])) for k in UNITS}})
    return sorted(rows, key=_badness, reverse=True)


def _badness(row: dict) -> tuple[float, float]:
    return abs(row["time_s"]["difference"] or 0.0), abs(row["slowest_kmh"]["difference"] or 0.0)


def estimated_steering(lap: Trace, length: float, wheelbase: float) -> np.ndarray:
    """Road-wheel angle (deg, + left) every GRID_M that a car without tyre slip would need for this path."""
    n = int(length / GRID_M)
    step, grid = length / n, np.arange(n) * length / n
    x, y = (gaussian_filter1d(np.interp(grid, lap.s, c, period=length), STEER_SMOOTH_M / step, mode="wrap")
            for c in (lap.x, lap.y))
    slope = lambda a: (np.roll(a, -1) - np.roll(a, 1)) / (2 * step)
    dx, dy = slope(x), slope(y)
    return np.degrees(np.arctan(wheelbase * (dx * slope(dy) - dy * slope(dx)) / np.hypot(dx, dy) ** 3))


def lifts(lap: Trace) -> tuple[int, int]:
    """How often the driver came off full throttle, and how often without braking before the next full throttle."""
    if not (lap.throttle >= FULL).any():
        return 0, 0
    start = -int(np.argmax(lap.throttle >= FULL))  # begin at full throttle, so that no lift is cut in two
    count, alone, off, braked = 0, 0, False, False
    for pedal, brake in zip(np.roll(lap.throttle, start), np.roll(lap.brake, start)):
        if not off and pedal < LIFTED:
            count, off, braked = count + 1, True, False
        braked |= bool(brake)
        if off and pedal >= FULL:
            alone, off = alone + (not braked), False
    return count, alone + (off and not braked)


def pedal_shares(lap: Trace) -> dict[str, float]:
    """Share of the lap time at full throttle, braking, and on neither pedal."""
    t = np.concatenate([[lap.t[-1] - lap.lap_s], lap.t, [lap.t[0] + lap.lap_s]])
    weight = (t[2:] - t[:-2]) / (2 * lap.lap_s)
    masks = {"full_throttle": lap.throttle >= FULL, "braking": lap.brake, "coasting": (lap.throttle < CLOSED) & ~lap.brake}
    return {name: float(weight[mask].sum()) for name, mask in masks.items()}


def compare_inputs(real: Trace, seen: Trace, length: float, wheelbase: float) -> dict:
    grid = np.arange(0, length, GRID_M)
    loops = looped(real, length), looped(seen, length)
    held = [np.clip(np.searchsorted(loop.s, grid, side="right") - 1, 0, None) for loop in loops]
    brakes = [loop.brake[at] for loop, at in zip(loops, held)]
    throttle = [np.interp(grid, loop.s, loop.throttle) for loop in loops]
    blur = float(np.median(np.diff(real.s))) + real.place_error  # a switch is known no better than this
    clear = np.ones(len(grid), dtype=bool)
    for loop in loops:
        switches = loop.s[1:][np.diff(loop.brake.astype(int)) != 0]
        clear &= (np.abs(grid[:, None] - switches) > blur).all(axis=1)
    both, either = (brakes[0] & brakes[1])[clear].sum(), (brakes[0] | brakes[1])[clear].sum()
    shares, counts = [pedal_shares(lap) for lap in (real, seen)], [lifts(lap) for lap in (real, seen)]
    # Each switch is known to a sample; such errors add up like a random walk.
    switched = max(np.count_nonzero(np.diff(lap.throttle >= FULL)) for lap in (real, seen))
    loose = float(np.median(np.diff(real.t))) * np.sqrt(max(switched, 1)) / real.lap_s
    return {**{f"{k}_share": versus(shares[0][k], shares[1][k], loose) for k in shares[0]},
            "throttle_lifts": versus(counts[0][0], counts[1][0], 1), "lifts_without_brake": versus(counts[0][1], counts[1][1], 1),
            "throttle_rms_points": float(np.sqrt(np.mean((throttle[0] - throttle[1]) ** 2))),
            "throttle_correlation": _correlation(*throttle),
            "brake_agreement": float((brakes[0] == brakes[1])[clear].mean()) if clear.any() else None,
            "brake_overlap": float(both / either) if either else None,  # agreement alone is high: most of a lap has no braking
            "steering_estimated": _steering(real, seen, length, wheelbase)}


def _steering(real: Trace, seen: Trace, length: float, wheelbase: float) -> dict:
    angles = [estimated_steering(lap, length, wheelbase) for lap in (real, seen)]
    moved = [float(np.abs(np.diff(a, append=a[0])).sum() / lap.lap_s) for a, lap in zip(angles, (real, seen))]
    known = np.interp(np.arange(len(angles[1])) * length / len(angles[1]), seen.s, seen.steer, period=length)
    error = None if np.isnan(known).any() else float(np.sqrt(np.mean((angles[1] - known) ** 2)))
    return {"note": "ESTIMATE from the driven path, same method for both; no real steering angle is published",
            "rms_difference_deg": float(np.sqrt(np.mean((angles[0] - angles[1]) ** 2))),
            "correlation": _correlation(*angles), "largest_deg": [float(np.abs(a).max()) for a in angles],
            "wheel_movement_deg_per_s": moved,  # less is smoother; [real, ours]
            "method_error_deg": error}  # against the simulator's true angle, so differences below it mean nothing


def _correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None


def compare_lap(circuit: str, ours: Trace, car) -> dict:
    track = load_road(circuit, car).track
    real = real_trace(circuit, track)
    seen = seen_like(ours, real, track.length)
    gaps = np.diff(real.t)
    return {"circuit": circuit, "used_for_fitting": circuit in FITTED_ON, "real_s": real.lap_s, "ours_s": ours.lap_s,
            "resolution": {"samples_per_s": float(1 / np.median(gaps)), "largest_gap_s": float(gaps.max()),
                           "place_m": real.place_error, "line_m": real.line_error, "speed_kmh": SPEED_STEP_KMH,
                           "brake": "on or off only", "steering": "not published, estimated"},
            "corners": compare_corners(real, seen, track.length),
            "inputs": compare_inputs(real, seen, track.length, car.wheelbase)}


def summary(laps: list[dict]) -> dict:
    """Means over the corners of one group of circuits, held to the resolution of a typical single corner."""
    out = {"circuits": [lap["circuit"] for lap in laps]}
    for k in UNITS:
        pairs = [c[k] for lap in laps for c in lap["corners"] if c[k]["verdict"] != "missing"]
        if pairs:
            real, ours = (np.array([p[side] for p in pairs], dtype=float) for side in ("real", "ours"))
            out[k] = {**versus(real.mean(), ours.mean(), float(np.median([p["resolution"] for p in pairs]))),
                      "corners": len(pairs), "corners_that_differ": sum(p["verdict"] == "differs" for p in pairs)}
    return out


# ------------------------------------------------------------------ report

def _cell(pair: dict, digits: int = 0) -> str:
    return {"missing": "-", "within resolution": "~"}.get(pair["verdict"]) or f"{pair['difference']:+.{digits}f}"


def _corner_line(c: dict) -> str:
    speeds = "/".join("-" if c["slowest_kmh"][side] is None else f"{c['slowest_kmh'][side]:.0f}" for side in ("ours", "real"))
    return (f"{c['corner']:>4}{c['at_m']:>7}{_cell(c['time_s'], 2):>8}{speeds:>9}" + "".join(
        f"{_cell(c[k], int(k == 'line_m')):>9}" for k in UNITS if k != "time_s"))


def print_lap(r: dict) -> None:
    res, inputs = r["resolution"], r["inputs"]
    print(f"\n{r['circuit']}: {r['ours_s']:.2f} s, real {r['real_s']:.2f} s. Real data: {res['samples_per_s']:.1f} samples/s, "
          f"longest gap {res['largest_gap_s']:.1f} s, place within {res['place_m']:.0f} m, line within {res['line_m']:.1f} m")
    print(f"{'no.':>4}{'at m':>7}{'time':>8}{'km/h':>9}" + "".join(f"{h:>9}" for h in HEADS))
    for c in r["corners"]:
        print(_corner_line(c))
    pairs = [k for k, v in inputs.items() if isinstance(v, dict) and "verdict" in v]
    print("  inputs, ours/real: " + ", ".join(f"{k} {inputs[k]['ours']:.3g}/{inputs[k]['real']:.3g}" for k in pairs))
    steer, shown = inputs["steering_estimated"], lambda x: "-" if x is None else f"{x:.2f}"
    print(f"  throttle correlation {shown(inputs['throttle_correlation'])}, brake agreement {shown(inputs['brake_agreement'])}, overlap "
          f"{shown(inputs['brake_overlap'])}; ESTIMATED steering: correlation {shown(steer['correlation'])}, method error "
          f"{shown(steer['method_error_deg'])} deg")


def print_group(title: str, laps: list[dict], means: dict) -> None:
    print(f"\n=== {title}: {', '.join(means['circuits'])}")
    for k, unit in UNITS.items():
        if k in means:
            m = means[k]
            print(f"  {k:16} mean difference {_cell(m, 2):>8} {unit:5} differs in {m['corners_that_differ']} of {m['corners']} corners")
    ranked = sorted(((c, lap["circuit"]) for lap in laps for c in lap["corners"]), key=lambda item: _badness(item[0]), reverse=True)
    print("  worst corners: " + "; ".join(f"{name} {c['corner']} ({_cell(c['time_s'], 2)} s, {_cell(c['slowest_kmh'])} km/h)"
                                          for c, name in ranked[:WORST_SHOWN]))


def usual_line(car: str) -> str:
    """The line that this car was fitted on."""
    return "fastest" if car == CORRECTED else "curvature"


def _lap_maker(args):
    """(name for the report, car, function that returns the simulated lap of a circuit)."""
    car, driver, fast = CARS[args.car], None, args.line == "fastest"
    if args.table:
        table = np.genfromtxt(args.table, delimiter=",", names=True)
        columns = {name: table[name] for name in table.dtype.names}
        return args.table.stem, car, lambda name: flying_lap(columns, load_road(name, car).track.length)
    if args.model:
        from f1sim.rl.evaluate import load_policy
        car, policy = CARS[json.loads((args.model.parent / "config.json").read_text())["car"]], load_policy(args.model)
        if not car.dynamic:
            raise SystemExit("this driver was trained on the simple car, which belongs to the 2019-20 laps")
        driver = lambda sim: lambda: policy(sim.observe())
    elif args.driver == "ideal":
        return "ideal", car, lambda name: limit_lap(args.car, name) if fast else ideal_trace(name, car)
    elif fast:
        from f1sim.sim.expert import ExpertDriver
        return "expert", car, lambda name: flying_lap(
            drive(name, race_car(args.car, name), lambda sim: ExpertDriver(sim, fast=True).act), load_road(name, car).track.length)
    return (args.model.parent.name if args.model else "expert"), car, lambda name: flying_lap(
        drive(name, car, driver), load_road(name, car).track.length)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("circuits", nargs="*", metavar="circuit", help="default: all")
    parser.add_argument("--car", default="f1-2025", choices=[n for n, c in CARS.items() if c.dynamic])
    who = parser.add_mutually_exclusive_group()
    who.add_argument("--driver", default="ideal", choices=("ideal", "expert"))
    who.add_argument("--model", type=Path, help="a trained driver, e.g. runs/x/best.zip")
    who.add_argument("--table", type=Path, help="a recorded car<N>.csv; name its one circuit too")
    parser.add_argument("--line", choices=("fastest", "curvature"), help="default: the one the car was fitted on, see above")
    parser.add_argument("--json", type=Path, help="default: out/corners_<driver>.json")
    args = parser.parse_args()
    args.line, known = args.line or usual_line(args.car), list(circuits(CARS[args.car]))
    if unknown := set(args.circuits) - set(known):
        parser.error(f"unknown circuit {', '.join(sorted(unknown))}; choose from {', '.join(known)}")
    if args.table and len(args.circuits) != 1:
        parser.error("--table needs exactly one circuit")
    label, car, lap_of = _lap_maker(args)
    laps, failed = [], {}
    for name in args.circuits or known:
        try:
            laps.append(compare_lap(name, lap_of(name), car))
            print_lap(laps[-1])
        except NoLap as error:
            failed[name] = str(error)
            print(f"\n{name}: {error}")
    groups = {"test circuits": [r for r in laps if not r["used_for_fitting"]],
              "circuits the car was fitted on": [r for r in laps if r["used_for_fitting"]]}
    report = {"driver": label, "line": args.line, "car": args.car if not args.model else "see the run's config.json", "failed": failed,
              **{title: {"summary": summary(group), "laps": group} for title, group in groups.items() if group}}
    for title in (t for t in groups if groups[t]):
        print_group(title, groups[title], report[title]["summary"])
    print("\nDifferences are ours - real. ~ is smaller than the real data can show, - is missing on one side.")
    target = args.json or Path("out") / f"corners_{label}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"written to {target}")


if __name__ == "__main__":
    main()
