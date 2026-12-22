"""Which numbers of the dynamic car disagree with real laps, measured the same way in both.

    python -m f1sim.validate_car                           the car as it is, on all circuits
    python -m f1sim.validate_car Monza Suzuka --margin 0.7
    python -m f1sim.validate_car --set brake_force=3.1e4   try other values (nothing is written)
    python -m f1sim.validate_car --proposed                the values proposed in docs/CALIBRATION.md
    python -m f1sim.validate_car --edges                   lap time against how much road the line may use
    python -m f1sim.validate_car Spielberg --model runs/x/best.zip   the car's limits on the path a trained driver took
    python -m f1sim.validate_car --fit                     how the proposed values were found (some minutes)

The simulated lap is the car's ideal lap (no driver). It is cut down to the places where the real lap has a sample
(about 4 a second) and then goes through the very same measuring code, so both are blurred alike. Real laps: the
fastest qualifying lap of 2023-2025 on each circuit, data/reference, one lap per circuit.
Each number is given per group of circuits: the car was fitted on "fit"; Silverstone and Suzuka are the "check";
"other" circuits have measured widths; on "wide?" circuits the widths are estimates, so judge no corner there.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from f1sim.car.dynamic import AIR_DENSITY, DynamicCar
from f1sim.car.params import CARS, GRAVITY, HillsAlong, speed_profile
from f1sim.car.race_car import race_car
from f1sim.track.fast_line import cached_fast_line
from f1sim.track.line import Line, line_through
from f1sim.track.road import circuits, least_margin, load_road
from f1sim.validate import CORNER_WINDOW_M, DRS_OPEN, FITTED_ON, REFERENCE, corners
from f1sim.validate_traces import BRAKE_ON, Trace, drive, flying_lap, real_trace, seen_like

CHECK = ("Silverstone", "Suzuka")                 # never used to choose a value
MEASURED_WIDTH = ("Spa", "Montreal", "Austin", "Shanghai", "MexicoCity", "SaoPaulo")  # widths from TUMFTM, as on fit and check circuits
GROUPS = ("fit", "check", "other", "wide?")
REAL_MARGIN_M = 0.0      # centre of the car to the white line that real drivers use at the limit [E], see `edge_use`
STEP_S = 0.1
SPEED_BANDS = ((45, 120, "slow"), (120, 200, "medium"), (200, 300, "fast"))   # km/h at the slowest point
TIMED_KMH = {"braking": ((260, 160), (160, 100)), "driving out": ((90, 140), (120, 160), (160, 220))}
PULL_KMH = ((180, 220), (220, 260), (260, 300), (300, 350))  # bands for full throttle on a straight
MARGINS_M = (1.5, 0.7, 0.0, -0.5, -1.0)  # -1.0 is as far as the simulator allows: all four wheels on the line
SETTLED = 5                   # samples of STEP_S at full throttle either side, so that gear changes do not count
STRAIGHT_G = 0.7              # below this much cornering the car counts as driving straight on
PATH_SMOOTH_M = 15.0          # positions are noisy; both laps are smoothed this much
AROUND_M = 50.0               # time through a corner: from this far before its slowest point to this far after
PROPOSED = {f.name: getattr(CARS["f1-2025-calibrated"], f.name) for f in fields(DynamicCar)  # docs/CALIBRATION.md
            if getattr(CARS["f1-2025-calibrated"], f.name) != f.default}


@dataclass(frozen=True, eq=False)
class Signals:
    """One lap at even time steps. `along` is m/s^2 with the pull of the hill taken out."""
    v: np.ndarray
    along: np.ndarray
    lateral: np.ndarray
    throttle: np.ndarray
    brake: np.ndarray
    flap: np.ndarray


def group_of(circuit: str) -> str:
    if circuit in FITTED_ON:
        return "fit"
    return "check" if circuit in CHECK else "other" if circuit in MEASURED_WIDTH else "wide?"


# ------------------------------------------------------------------ the two laps

@lru_cache(maxsize=None)
def real_of(circuit: str) -> tuple[Trace, np.ndarray]:
    """The real lap on the road, and whether the flap was open at each of its samples."""
    d = np.genfromtxt(REFERENCE / f"{circuit}.csv", delimiter=",", names=True)
    lap = real_trace(circuit, load_road(circuit, CARS["f1-2025"]).track)
    return lap, d["drs"][np.isin(d["time"], lap.t)] >= DRS_OPEN


def ideal_on(circuit: str, car: DynamicCar, margin: float) -> Trace:
    """On the fastest line of this very car. A new car takes half a minute, after that the line is kept.

    Between walls the car stays inside the lines, whatever the margin asked for."""
    return ideal_along(circuit, car, cached_fast_line(load_road(circuit, car), car, least_margin(circuit, margin)))


def limit_lap(name: str, circuit: str) -> Trace:
    """The real limit of the car called `name` in CARS as it races at `circuit`: with the wings of the circuit if it has any, on its
    fastest line, its centre up to the white line. The report (f1sim.realism) and validate_corners judge the corrected car by this."""
    return ideal_on(circuit, race_car(name, circuit), REAL_MARGIN_M)


def line_of(circuit: str, lap: Trace) -> Line:
    track, grid = (road := load_road(circuit, CARS["f1-2025"]).track), np.arange(0, road.length, 4.0)
    return line_through(track, np.column_stack([
        gaussian_filter1d(np.interp(grid, lap.s, c, period=track.length), 2, mode="wrap") for c in (lap.x, lap.y)]))


def ideal_along(circuit: str, car: DynamicCar, line: Line, hilly: bool = True) -> Trace:
    """The car's ideal lap on a line, with the pedals that its forces need. `hilly=False` leaves out hills and banking."""
    road = load_road(circuit, car)
    hills, (real, flap) = HillsAlong(road, line), real_of(circuit)  # DRS where the real driver used it
    flap = flap[np.clip(np.searchsorted(real.s, line.station_s), 0, len(flap) - 1)]
    v, accel, seconds = speed_profile(line, car, flap, hills if hilly else None)
    force = (accel + GRAVITY * np.sin(hills.slope) + car.drag_force(v) / car.mass) * car.mass * car.rotating
    ds, unknown = line.length / len(v), np.full(len(v), np.nan)
    s = np.unwrap(line.station_s, period=road.track.length)
    s = np.maximum.accumulate(s - road.track.length * round(s[0] / road.track.length))
    return Trace(seconds, np.concatenate([[0.0], np.cumsum(2 * ds / (v + np.roll(v, -1)))[:-1]]), s, v,
                 100 * np.clip(force * v / car.power, 0, 1), -100 * force / car.brake_force > BRAKE_ON, unknown,
                 line.points[:, 0], line.points[:, 1], line.offset, unknown)


# ------------------------------------------------------------------ measuring one lap

def signals(lap: Trace, flap: np.ndarray, slope: np.ndarray) -> Signals:
    """`flap` and `slope` belong to the samples of the lap."""
    t = np.arange(lap.t[0], lap.t[-1], STEP_S)
    at = lambda y: np.interp(t, lap.t, y)
    held = np.clip(np.searchsorted(lap.t, t, side="right") - 1, 0, None)
    v = at(lap.v)
    along = savgol_filter(v, 7, 1, deriv=1, delta=STEP_S) + GRAVITY * np.sin(at(slope))
    return Signals(v, along, v**2 * np.abs(np.interp(at(lap.s), *path_curvature(lap))), at(lap.throttle),
                   lap.brake[held], flap[held])


def path_curvature(lap: Trace) -> tuple[np.ndarray, np.ndarray]:
    grid = np.arange(lap.s[0], lap.s[-1], 2.0)
    x, y = (gaussian_filter1d(np.interp(grid, lap.s, c), PATH_SMOOTH_M / 2.0) for c in (lap.x, lap.y))
    dx, dy = np.gradient(x, 2.0), np.gradient(y, 2.0)
    return grid, (dx * np.gradient(dy, 2.0) - dy * np.gradient(dx, 2.0)) / np.hypot(dx, dy) ** 3


def crossing(lap: Trace, i: int, level: float) -> tuple[float, float]:
    """(time, place) at which the speed passes `level` (m/s) between samples i and i + 1."""
    share = (level - lap.v[i]) / (lap.v[i + 1] - lap.v[i])
    return lap.t[i] + share * (lap.t[i + 1] - lap.t[i]), lap.s[i] + share * (lap.s[i + 1] - lap.s[i])


def changes(lap: Trace, start_kmh: float, end_kmh: float) -> list[tuple[float, float, float]]:
    """(place, seconds, metres) of every uninterrupted change of speed from the first to the second value."""
    sign, (a, b) = np.sign(end_kmh - start_kmh), (start_kmh / 3.6, end_kmh / 3.6)
    v, found = sign * lap.v, []
    for i in np.flatnonzero((v[:-1] < sign * a) & (v[1:] >= sign * a)):
        j = i + 1
        while j < len(v) and v[j] < sign * b and v[j] >= v[j - 1]:
            j += 1
        if j < len(v) and v[j] >= sign * b:
            (t0, s0), (t1, s1) = crossing(lap, i, a), crossing(lap, j - 1, b)
            found.append((s0, t1 - t0, s1 - s0))
    return found


def matched(real: list[tuple], ours: list[tuple], reach: float = 150.0) -> list[tuple[tuple, tuple]]:
    """Pairs that happen at the same place on the road, each used once."""
    pairs, left = [], list(ours)
    for r in real:
        near = min(left, key=lambda o: abs(o[0] - r[0]), default=None)
        if near is not None and abs(near[0] - r[0]) <= reach:
            pairs.append((r, near))
            left.remove(near)
    return pairs


# ------------------------------------------------------------------ trying other values

@dataclass(frozen=True)
class TrialCar(DynamicCar):
    """DynamicCar plus the share of the tyres' grip that braking can use (`traction` is that for driving)."""
    brake_share: float = 1.0

    def slowing_down(self, v, free):
        if self.brake_share == 1.0:
            return super().slowing_down(v, free)
        discs = self.brake_force / self.mass / self.rotating
        return np.minimum(discs, self.brake_share * _tyres_only(self)._at("stop", v)) * free + self._at("drag", v)


@lru_cache(maxsize=256)
def _tyres_only(car: TrialCar) -> DynamicCar:
    return DynamicCar(**{f.name: getattr(car, f.name) for f in fields(DynamicCar)} | {"brake_force": 1e9})


# ------------------------------------------------------------------ comparing

def slope_at(circuit: str, s: np.ndarray) -> np.ndarray:
    road = load_road(circuit, CARS["f1-2025"])
    return np.interp(s, road.track.s, road.slope, period=road.track.length)


def pull(lap: Signals, band: tuple[int, int], flap: bool) -> float:
    """Median acceleration at full throttle on a straight, m/s^2, NaN with too few samples."""
    settled = minimum_filter1d(lap.throttle, 2 * SETTLED + 1) >= 98
    use = (settled & (lap.lateral < STRAIGHT_G * GRAVITY) & (lap.flap == flap)
           & (lap.v * 3.6 >= band[0]) & (lap.v * 3.6 < band[1]))
    return float(np.median(lap.along[use])) if use.sum() >= 5 else np.nan


def corner_pairs(real: Trace, ours: Trace, length: float) -> dict[str, list[tuple[float, float]]]:
    """Slowest speed (km/h) and time (s) of every corner of the real lap, real and ours, by speed band."""
    n = int(length / 2.0)
    grid, reach = np.arange(n) * length / n, int(CORNER_WINDOW_M / 2)
    v, w = (np.interp(grid, lap.s, lap.v, period=length) for lap in (real, ours))
    out = {f"{what}, {band[2]} corners": [] for what in ("slowest km/h", "seconds") for band in SPEED_BANDS}
    for i in corners(grid / length, v, length):
        name = next((b[2] for b in SPEED_BANDS if b[0] <= v[i] * 3.6 < b[1]), None)
        if name is None:
            continue
        near = np.arange(i - reach, i + reach) % n
        inside = np.arange(i - int(AROUND_M / 2), i + int(AROUND_M / 2) + 1) % n
        out[f"slowest km/h, {name} corners"].append((v[i] * 3.6, w[near].min() * 3.6))
        out[f"seconds, {name} corners"].append(tuple(float(np.sum(length / n / x[inside])) for x in (v, w)))
    return out


def measure(circuit: str, car: DynamicCar, margin: float = REAL_MARGIN_M, lap: Trace | None = None,
            more=None) -> dict[str, list[tuple[float, float]]]:
    """Real and ours. `lap`: judge this one, not the ideal lap. `more`: further pairs from (real, ours, length)."""
    length = load_road(circuit, car).track.length
    real, flap = real_of(circuit)
    ideal = lap or ideal_on(circuit, car, margin)
    ours = seen_like(ideal, real, length)
    a, b = (signals(x, flap, slope_at(circuit, real.s)) for x in (real, ours))
    even = np.arange(0, length, 2.0)
    v, w = (3.6 * np.interp(even, x.s, x.v, period=length) for x in (real, ours))
    out = {"lap s": [(real.lap_s, ideal.lap_s)], "speed trace rms km/h": [(0.0, float(np.sqrt(np.mean((v - w) ** 2))))],
           "mean speed km/h": [(v.mean(), w.mean())],
           "top km/h, flap closed": [(real.v[~flap].max() * 3.6, ours.v[~flap].max() * 3.6)],
           "top km/h, flap open": [(real.v[flap].max() * 3.6, ours.v[flap].max() * 3.6)],
           "hardest braking g": [(-a.along.min() / GRAVITY, -b.along.min() / GRAVITY)]}
    for what, spans in TIMED_KMH.items():
        for span in spans:
            pairs = matched(changes(real, *span), changes(ours, *span))
            for k, unit in ((1, "s"), (2, "m")):
                out[f"{what} {span[0]}-{span[1]} {unit}"] = [(r[k], o[k]) for r, o in pairs]
    out |= corner_pairs(real, ours, length) | (more(real, ours, length) if more else {})
    for flap_open in (False, True):
        for band in PULL_KMH:
            pair = pull(a, band, flap_open), pull(b, band, flap_open)
            out[f"pull {band[0]}-{band[1]} m/s2{' DRS' * flap_open}"] = [] if np.isnan(pair).any() else [pair]
    return out


def summarise(laps: dict[str, dict]) -> dict[str, dict[str, dict]]:
    """metric -> group -> means, bias (ours - real), its standard error, number of pairs and of laps."""
    out = {}
    for metric in next(iter(laps.values())):
        for group in GROUPS:
            per_lap = [found[metric] for c, found in laps.items() if group_of(c) == group and found[metric]]
            if per_lap:
                x = np.array([p for pairs in per_lap for p in pairs])
                gap = x[:, 1] - x[:, 0]
                spread = gap.std(ddof=1) / np.sqrt(len(gap)) if len(gap) > 1 else np.nan
                out.setdefault(metric, {})[group] = {
                    "real": x[:, 0].mean(), "ours": x[:, 1].mean(), "bias": gap.mean(), "error": spread,
                    "size": np.abs(gap).mean(), "pairs": len(x), "laps": len(per_lap)}
    return out


def standing_figures(car: DynamicCar) -> dict[str, float]:
    """0-100, 0-200 km/h (s) in the simulator on a flat road, and 300-0 km/h (s, m) from the car's limits."""
    from f1sim.sim.batch import BatchSim  # compiled code, only loaded here
    sim, times = BatchSim(["Monza"], 1, car, plain=True), {}
    sim.free_drive = True
    for goal in (100, 200):
        while sim.v[0] * 3.6 < goal and sim.t[0] < 30:
            before = sim.v[0] * 3.6
            sim.step(np.array([[0.0, 1.0]]))
        times[f"0-{goal} km/h s"] = float(sim.t[0] - sim.dt * (sim.v[0] * 3.6 - goal) / (sim.v[0] * 3.6 - before))
    v = np.linspace(0.0, 300 / 3.6, 400)
    stop = np.array([car.slowing_down(x, 1.0) for x in v])
    return times | {"300-0 km/h s": float(np.trapezoid(1 / stop, v)), "300-0 km/h m": float(np.trapezoid(v / stop, v))}


def edge_use(circuit: str) -> np.ndarray:
    """Least distance (m) from the recorded path to a white line in each corner; negative is beyond it.

    Not how close the driver came: OpenF1 gives every car of a circuit the same path, see docs/CALIBRATION.md.
    """
    track, (real, _) = load_road(circuit, CARS["f1-2025"]).track, real_of(circuit)
    grid = np.arange(0, track.length, 2.0)
    offset, v = (np.interp(grid, real.s, y, period=track.length) for y in (real.offset, real.v))
    left, right = (np.interp(grid, track.s, w, period=track.length) for w in (track.w_left, track.w_right))
    room = np.minimum(left - offset, right + offset)
    return np.array([room[np.arange(i - 50, i + 75) % len(grid)].min() for i in corners(grid / track.length, v, track.length)])


# ------------------------------------------------------------------ finding values (fit circuits only)

def fit_pull(names) -> dict[str, float]:
    """One power and flap factor for all circuits, but drag per circuit: teams change wings. Drag: the median."""
    rows = []
    for c in names:
        real, flap = real_of(c)
        x = signals(real, flap, slope_at(c, real.s))
        use = (minimum_filter1d(x.throttle, 2 * SETTLED + 1) >= 98) & (x.lateral < STRAIGHT_G * GRAVITY) & (x.v > 45)
        rows.append((x.v[use], x.along[use], x.flap[use]))

    def miss(p):
        out = []
        for (v, along, flap), drag in zip(rows, p[2:]):
            car = DynamicCar(power=p[0] * 1e5, drag_area=drag)
            saved = 0.5 * AIR_DENSITY * drag * (1 - p[1]) * v**2 * flap
            out.append((car.power / v / car.rotating - car.drag_force(v) + saved) / car.mass - along)
        return np.concatenate(out)

    found = least_squares(miss, [6.0, 0.8] + [1.2] * len(rows), loss="soft_l1", f_scale=0.5).x
    print("power and flap", found[:2].round(3), "drag area", dict(zip(names, found[2:].round(2).tolist())))
    return {"power": found[0] * 1e5, "drag_area": np.median(found[2:]), "drs_drag": found[1]}


def fit_limits(car: TrialCar, names, margin: float = REAL_MARGIN_M) -> TrialCar:
    """Braking and traction from timed changes of speed, never from lap time. Tyre grip: see calibrate.py."""
    spans = [f"{what} {a}-{b} s" for what, timed in TIMED_KMH.items() for a, b in timed[:2]]

    def miss(x):  # one number per speed span, because which stops can be matched changes with the car
        found = [measure(c, replace(car, brake_share=x[0], traction=x[1]), margin) for c in names]
        logs = [np.log([o / r for m in found for r, o in m[k]]) for k in spans]
        return np.array([np.mean(x) * np.sqrt(len(x)) if len(x) else 0.0 for x in logs])

    x = least_squares(miss, [0.7, 0.7], bounds=([0.3, 0.3], [1, 1]), diff_step=0.04, max_nfev=8).x
    return replace(car, brake_share=x[0], traction=x[1])


# ------------------------------------------------------------------ report

def print_report(car: DynamicCar, names, margin: float) -> None:
    table = summarise({c: measure(c, car, margin) for c in names})
    print(f"line keeps {margin:+.1f} m from the car's centre to the white line. real -> ours, bias +- standard error (pairs/laps)")
    for metric, groups in table.items():
        print(metric)
        for group, r in groups.items():
            error = "" if np.isnan(r["error"]) else f" +-{r['error']:.2f}"
            share = f"{r['bias'] / r['real']:+.1%}, " if r["real"] else ""
            print(f"    {group:6}{r['real']:8.2f} ->{r['ours']:8.2f}  {r['bias']:+7.2f}{error}  "
                  f"({share}{r['pairs']}/{r['laps']})")
    print("flat road:", *(f"{k} {v:.2f}," for k, v in standing_figures(car).items()))


def print_edges(car: DynamicCar, names) -> None:
    print("ideal lap / real lap when the car's centre may come this close to the white line (m), and the recorded path")
    print(f"{'':13}" + "".join(f"{m:>8}" for m in MARGINS_M) + "   recorded path (the same for all cars), closest in a corner: quarter, median, three quarters")
    for c in names:
        print(f"{c:13}" + "".join(f"{ideal_on(c, car, m).lap_s / real_of(c)[0].lap_s:8.3f}" for m in MARGINS_M) + "   " + " ".join(
            f"{x:+.1f}" for x in np.percentile(edge_use(c), [25, 50, 75])) + f"   {group_of(c)}", flush=True)


def print_driver(car: DynamicCar, circuit: str, model: Path) -> None:
    """A driver cannot beat the limits of its own car on its own path, but it can beat our line. Which one is it?"""
    from f1sim.rl.evaluate import load_policy
    track, (real, _), policy = load_road(circuit, car).track, real_of(circuit), load_policy(model)
    lap = flying_lap(drive(circuit, CARS["f1-2025"], lambda sim: lambda: policy(sim.observe())), track.length)
    left, right = (np.interp(lap.s, track.s, w, period=track.length) for w in (track.w_left, track.w_right))
    room, path = np.minimum(left - lap.offset, right + lap.offset), line_of(circuit, lap)
    print(f"{circuit}: real {real.lap_s:.2f} s, driver {lap.lap_s:.2f} s; its centre is over a white line in {np.mean(room < 0):.1%} "
          f"of the samples, by at most {max(0.0, -room.min()):.2f} m\nslowest speeds in km/h, real first, by corner band:")
    for name, ours in {"driver": lap, "limits on its path": ideal_along(circuit, car, path),
                       "limits on our line": ideal_on(circuit, car, REAL_MARGIN_M)}.items():
        pairs = corner_pairs(real, seen_like(ours, real, track.length), track.length)
        print(f"  {name:19}{ours.lap_s:7.2f} s  " + "; ".join(
            f"{k[14:-8]} " + " ".join(f"{r:.0f}/{o:.0f}" for r, o in v) for k, v in pairs.items() if k.startswith("slowest")))


def changed(car: TrialCar, settings: list[str]) -> TrialCar:
    known, values = {f.name for f in fields(TrialCar) if isinstance(f.default, float)}, {}
    for text in settings:
        name, _, number = text.partition("=")
        if name not in known:
            raise ValueError(f"unknown setting {name!r}; choose from {', '.join(sorted(known))}")
        values[name] = float(number)
        if not 0 < values[name] < np.inf:
            raise ValueError(f"{name} must be a positive number, got {number}")
    return replace(car, **values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    known = list(circuits(CARS["f1-2025"]))
    parser.add_argument("circuits", nargs="*", metavar="circuit", help="default: all")
    parser.add_argument("--margin", type=float, default=REAL_MARGIN_M, help="m from the car's centre to the white line")
    parser.add_argument("--set", nargs="*", default=[], metavar="name=value")
    for flag in ("--proposed", "--edges", "--fit"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--model", type=Path, help="a driver trained on f1-2025, e.g. runs/x/best.zip; name one circuit")
    args = parser.parse_args()
    if unknown := set(args.circuits) - set(known):
        parser.error(f"unknown circuit {', '.join(sorted(unknown))}; choose from {', '.join(known)}")
    try:
        car = changed(TrialCar(**(PROPOSED if args.proposed else {})), args.set)
    except ValueError as error:
        parser.error(str(error))
    if args.model:
        if len(args.circuits) != 1:
            parser.error("--model needs exactly one circuit")
        if not args.model.is_file():
            parser.error(f"no such model: {args.model}")
        print_driver(car, args.circuits[0], args.model)
    elif args.fit:
        found = fit_limits(replace(car, **fit_pull(FITTED_ON)), FITTED_ON, args.margin)
        print({name: float(f"{getattr(found, name):.4g}") for name in (*PROPOSED, "brake_share")})
    elif args.edges:
        print_edges(car, args.circuits or known)
    else:
        print_report(car, args.circuits or known, args.margin)


if __name__ == "__main__":
    main()
