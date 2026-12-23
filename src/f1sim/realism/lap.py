"""What the car's ideal lap says: lap time, corners, straights, braking and driving out, against one real qualifying lap.

The measuring itself is that of validate_car and calibrate, so the numbers are those of docs/CALIBRATION.md, but for the
car with the wings of the circuit. The real lap is OpenF1's fastest qualifying lap of 2023-2025.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from f1sim.calibrate import straights
from f1sim.car.dynamic import AIR_DENSITY
from f1sim.car.race_car import race_car
from f1sim.sim.weather import Weather
from f1sim.track.catalog_v2 import CIRCUITS
from f1sim.track.facts import FACTS
from f1sim.track.fast_line import CACHE, cached_fast_line
from f1sim.track.road import least_margin, load_road
from f1sim.validate import CORNER_WINDOW_M, FITTED_ON, REFERENCE, corners
from f1sim.validate_car import AROUND_M, CHECK, REAL_MARGIN_M, SPEED_BANDS, TIMED_KMH, ideal_along, measure, real_of
from f1sim.validate_traces import Trace, seen_like

from . import stops
from .figures import LIMITS, figure, missing

CAR = "f1-2025-calibrated"
SOURCE = "OpenF1, fastest qualifying lap 2023-2025, about 4 samples/s [M]"
NO_STOP = "no stop of four cars here, or no data/local/openf1"
STOPS_SOURCE = "OpenF1, best qualifying laps of up to 14 cars per circuit, median over the cars [M]"
GROUPS = ("fit", "check", "other", "estimated widths")
LINE_S = 0.4         # two starts of the search for the line end up to this far apart [M], see track/fast_line.py
SPEED_KMH = 1.0      # the real speed comes in whole km/h [M]
LEAST_TIME_S = 0.05  # no time between two places is trusted further than this [E]
STEP_M = 2.0


def group_of(circuit: str) -> str:
    """fit: tyres, power, brakes and traction were fitted here. check: never used to choose a value.

    Wings (drag) and DRS zones come from the same real lap on every circuit, so straights are independent nowhere."""
    if circuit in FITTED_ON:
        return "fit"
    if circuit in CHECK:
        return "check"
    return "estimated widths" if has_estimated_widths(circuit) else "other"


def has_estimated_widths(circuit: str) -> bool:
    return "widths estimated" in CIRCUITS[circuit].note


def ideal_lap(circuit: str, car=None, lines: Path = CACHE) -> Trace:
    """The limit of the car that races here. The line is worked out anew for a changed car or road, a minute each."""
    car = car or race_car(CAR, circuit)
    return ideal_along(circuit, car, cached_fast_line(load_road(circuit, car), car, least_margin(circuit, REAL_MARGIN_M), lines))


def in_its_air(circuit: str):
    """The car as a point car in standard air that feels the thin air of the circuit, wings chosen for that air."""
    density = Weather(altitude=FACTS[circuit].altitude_m).density
    car, share = race_car(CAR, circuit, density), density / AIR_DENSITY
    return replace(car, lift_area=car.lift_area * share, drag_area=car.drag_area * share)


def why_no_lap(circuit: str) -> str | None:
    lacking = [f.name for f in (REFERENCE / "laps.json", REFERENCE / f"{circuit}.csv") if not f.is_file()]
    return f"data/reference/{lacking[0]} is not here; fetch it with tools/fetch_real_laps.py" if lacking else None


def measure_circuit(circuit: str, lines: Path = CACHE) -> dict:
    """Everything of one circuit that follows from the ideal lap. `pairs` are kept for the means over groups."""
    if why := why_no_lap(circuit):
        return {"circuit": circuit, "group": group_of(circuit), "why": why, "figures": [
            missing("lap", "ideal lap", circuit, "s", why, SOURCE)], "pairs": {}, "corners": []}
    car, length = race_car(CAR, circuit), load_road(circuit, race_car(CAR, circuit)).track.length
    real, ideal = real_of(circuit)[0], ideal_lap(circuit, lines=lines)
    found = measure(circuit, car, lap=ideal, more=straights)
    rows = corner_rows(real, seen_like(ideal, real, length), length)
    pairs = _pairs(found, rows, real) | _stops(circuit, ideal, real)
    line = cached_fast_line(load_road(circuit, car), car, least_margin(circuit, REAL_MARGIN_M), lines)
    thin = ideal_along(circuit, in_its_air(circuit), line).lap_s
    figures = [figure(where=circuit, **told) for told in pairs.values()]
    figures.append(figure("lap", "ideal lap in the air of the circuit", circuit, "s", [(real.lap_s, thin)], limit=None,
                          resolution=100 * LINE_S / real.lap_s, source=SOURCE, note="same line, density from its altitude"))
    return {"circuit": circuit, "group": group_of(circuit), "why": None, "figures": figures, "pairs": pairs, "corners": rows}


def _pairs(found: dict, rows: list[dict], real: Trace) -> dict[str, dict]:
    """Name -> the arguments of `figure` without the place."""
    out = {}

    def add(section, what, unit, pairs, limit, resolution, **more):
        out[what] = {"section": section, "what": what, "unit": unit, "pairs": pairs, "limit": limit, "resolution": resolution,
                     "source": SOURCE} | more

    add("lap", "ideal lap", "s", found["lap s"], LIMITS["lap"], 100 * LINE_S / real.lap_s)
    for _, _, band in SPEED_BANDS:
        here = [r for r in rows if r["band"] == band]
        add("corners", f"slowest speed, {band}", "km/h", [(r["real_kmh"], r["ours_kmh"]) for r in here], LIMITS["corner speed"],
            _middle([100 * r["kmh_resolution"] / r["real_kmh"] for r in here]))
        add("corners", f"time through, {band}", "s", [(r["real_s"], r["ours_s"]) for r in here], LIMITS["corner time"],
            _middle([100 * r["s_resolution"] / r["real_s"] for r in here]))
    add("straights", "speed at the end of straights", "km/h", found["end of straight km/h"], LIMITS["top speed"], 2 * SPEED_KMH,
        relative=False, note="the wings were set from this lap's drag")
    add("straights", "top speed", "km/h", found["top km/h, flap open"], LIMITS["top speed"], 2 * SPEED_KMH, relative=False,
        note="with the flap open")  # with it shut the highest speed is that of the first metres of braking, no top speed
    add("straights", "speed along the lap, rms", "km/h", found["speed trace rms km/h"], None, 2 * SPEED_KMH, relative=False)
    gap = float(np.median(np.diff(real.t)))
    fastest = float(np.median(np.diff(real.s)[real.v[:-1] > 60.0]))
    add("braking", "starts to brake later by", "m", found["brakes later by m"], LIMITS["brake point"], fastest, relative=False)
    add("braking", "hardest braking", "g", found["hardest braking g"], None, None,
        note="no verdict: one lap at 4 samples a second reads 0.6 g too little and varies from 3.7 to 6.0 g, see realism/stops.py")
    for a, b in TIMED_KMH["braking"]:
        timed = found[f"braking {a}-{b} s"]
        add("braking", f"braking {a}-{b} km/h", "s", timed, LIMITS["braking"], _middle([100 * 0.25 * gap / r for r, _ in timed]))
    for a, b in TIMED_KMH["driving out"]:
        add("traction", f"driving out {a}-{b} km/h", "s", found[f"driving out {a}-{b} s"], None, None,
            note="no verdict: one lap has about three samples in it, see the many cars below")
    return out


def _stops(circuit: str, ideal: Trace, real: Trace) -> dict[str, dict]:
    """The stops of up to 14 cars and how they drive out of corners, as `_pairs`."""
    gap, out = float(np.median(np.diff(real.t))), {}
    for section, name, found in (("braking", "stops", stops.stops), ("traction", "driving out", stops.exits)):
        for (a, b), timed in found(circuit, ideal).items():
            what = f"{name} {a}-{b} km/h, many cars"
            out[what] = {"section": section, "what": what, "unit": "s", "pairs": timed, "limit": LIMITS[section], "source": STOPS_SOURCE,
                         "resolution": _middle([100 * 0.25 * gap / r for r, _ in timed]),
                         "note": "" if timed else NO_STOP}
    return out


def _middle(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def corner_rows(real: Trace, seen: Trace, length: float) -> list[dict]:
    """Every corner of the real lap in driving order, as validate_car.corner_pairs measures it."""
    n = int(length / STEP_M)
    grid, reach, around = np.arange(n) * length / n, int(CORNER_WINDOW_M / STEP_M), int(AROUND_M / STEP_M)
    v, w = (np.interp(grid, lap.s, lap.v, period=length) for lap in (real, seen))
    rows = []
    for i in corners(grid / length, v, length):
        band = next((b[2] for b in SPEED_BANDS if b[0] <= v[i] * 3.6 < b[1]), None)
        if band is None:
            continue
        near, inside = np.arange(i - reach, i + reach) % n, np.arange(i - around, i + around + 1) % n
        times = [float(np.sum(length / n / x[inside])) for x in (v, w)]
        at = int(np.abs(real.s - grid[i]).argmin())
        beside = real.v[[at - 1, (at + 1) % len(real.v)]]
        rows.append({"at_m": round(float(grid[i])), "band": band, "real_kmh": round(float(v[i]) * 3.6, 2),
                     "ours_kmh": round(float(w[near].min()) * 3.6, 2), "real_s": round(times[0], 4), "ours_s": round(times[1], 4),
                     "kmh_resolution": round(max(SPEED_KMH, 3.6 * float(np.abs(beside - real.v[at]).sum()) / 8), 2),
                     "s_resolution": round(max(LEAST_TIME_S, 2 * real.place_error / float(v[inside[0]] + v[inside[-1]])), 3)})
    return rows


def over_groups(measured: list[dict]) -> list[dict]:
    """The same figures over all events of each group of circuits, and over all circuits."""
    out = []
    for group in (*GROUPS, "all circuits"):
        laps = [m for m in measured if m["pairs"] and group in (m["group"], "all circuits")]
        for what in laps[0]["pairs"] if laps else ():
            told = [m["pairs"][what] for m in laps]
            pairs = [p for t in told for p in t["pairs"]]
            note = "" if pairs and told[0].get("note") == NO_STOP else told[0].get("note", "")
            out.append(figure(where=group, **told[0] | {"pairs": pairs, "note": note,
                                                        "resolution": _middle([t["resolution"] for t in told if t["resolution"]])}))
    return out
