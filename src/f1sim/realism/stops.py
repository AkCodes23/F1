"""How long every braking and every drive out of a corner takes between two speeds: up to 14 real cars per circuit against the car's
ideal lap.

    python -m f1sim.realism.stops            all circuits
    python -m f1sim.calibrate --brakes       the braking force that these stops ask for

The report used to judge braking by the hardest moment of one lap. That says little: at 4 samples a second the ideal car, which brakes
with 5.1 g, is read as 4.4 g, and the reading of a single real lap varies from 3.7 to 6.0 g between circuits [M]. The time of a whole
stop needs no derivative, and the median over the cars that made it leaves out one driver's mistake. Driving out has the same flaw: from
120 to 160 km/h it takes 0.8 s, three samples, and one
lap read Monaco 19% too slow where 14 cars put its four exits between 16% too fast and 7% too slow [M].

Real: best qualifying laps, OpenF1, data/local/openf1 (tools/fetch_more_laps.py), kept on this computer only. Ours is read at the very
places where the real car has a sample, so both are blurred alike. Cars that brake equally read equal; of a difference the blur hides
up to half, so a miss is larger than it looks. A driver who brakes below the limit counts as a car that brakes less.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from f1sim.car.params import CARS
from f1sim.track.road import load_road
from f1sim.validate import REFERENCE
from f1sim.validate_traces import Trace, looped

LAPS = REFERENCE.parent / "local" / "openf1"
SPANS_KMH = ((300, 250), (250, 200), (200, 150), (150, 100))
OUT_KMH = ((90, 140), (120, 160), (160, 220), (220, 270))
LEAST_CARS = 4        # a place where fewer of them braked is left out [E]
PLACE_M = 60.0        # stops that begin this close together are the same one [E]
REACH_M = 100.0       # ours belongs to a real one that begins within this [E]


def slowings(t: np.ndarray, kmh: np.ndarray, high: float, low: float) -> list[tuple[float, float]]:
    """(when it passes `high`, seconds until `low`) of every uninterrupted loss of speed from the one to the other."""
    found = []
    for i in np.flatnonzero((kmh[:-1] > high) & (kmh[1:] <= high)):
        j = i + 1
        while j < len(kmh) and kmh[j] > low and kmh[j] <= kmh[j - 1]:
            j += 1
        if j < len(kmh) and kmh[j] <= low:
            passed = lambda k, level: t[k] + (level - kmh[k]) / (kmh[k + 1] - kmh[k]) * (t[k + 1] - t[k])
            found.append((float(passed(i, high)), float(passed(j - 1, low) - passed(i, high))))
    return found


@lru_cache(maxsize=None)
def real_laps(circuit: str, folder: Path = LAPS) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
    """(s, km/h, m from the line) of the samples of every car's best lap. Empty where there are none."""
    file, length = folder / circuit / "qualifying.npz", load_road(circuit, CARS["f1-2025"]).track.length
    if not file.is_file():
        return ()
    log, out = np.load(file), []
    for name in (k[:-4] for k in log.files if k.endswith("_car")):
        t, kmh, lap_s = log[f"{name}_car"][:, 0], log[f"{name}_car"][:, 1], float(log[f"{name}_lap_s"])
        if not lap_s > 0 or not (np.diff(t) > 0).all():
            continue
        driven = np.concatenate([[0.0], np.cumsum(0.5 * (kmh[1:] + kmh[:-1]) / 3.6 * np.diff(t))])
        driven -= np.interp(0.0, t, driven)
        if (whole := np.interp(lap_s, t, driven)) > 0:
            out.append((t, kmh, driven * length / whole))
    return tuple(out)


def gains(t: np.ndarray, kmh: np.ndarray, low: float, high: float) -> list[tuple[float, float]]:
    """(when it passes `high`, seconds since `low`) of every uninterrupted gain of speed: a loss, seen backwards."""
    return [(-at, took) for at, took in slowings(-t[::-1], kmh[::-1], high, low)]


def exits(circuit: str, ideal: Trace, folder: Path = LAPS) -> dict[tuple[int, int], list[tuple[float, float]]]:
    """As `stops`, of driving out of corners."""
    return _timed(circuit, ideal, folder, OUT_KMH, gains)


def stops(circuit: str, ideal: Trace, folder: Path = LAPS) -> dict[tuple[int, int], list[tuple[float, float]]]:
    """(real, ours) in seconds for every span of speed and every place where enough cars braked: medians over the cars."""
    return _timed(circuit, ideal, folder, SPANS_KMH, slowings)


def _timed(circuit: str, ideal: Trace, folder: Path, spans, changes) -> dict[tuple[int, int], list[tuple[float, float]]]:
    loop = looped(ideal, load_road(circuit, CARS["f1-2025"]).track.length)
    found: dict[tuple[int, int], list[tuple[float, float, float]]] = {span: [] for span in spans}
    for t, kmh, s in real_laps(circuit, folder):
        mine, clock = 3.6 * np.interp(s, loop.s, loop.v), np.interp(s, loop.s, loop.t)
        for span, events in found.items():
            ours = [(float(np.interp(at, clock, s)), took) for at, took in changes(clock, mine, *span)]
            for at, took in changes(t, kmh, *span):
                place = float(np.interp(at, t, s))
                near = min(ours, key=lambda o: abs(o[0] - place), default=None)
                if near is not None and abs(near[0] - place) <= REACH_M:
                    events.append((place, took, near[1]))
    return {span: [tuple(np.median(np.array(group)[:, 1:], axis=0)) for group in _places(events) if len(group) >= LEAST_CARS]
            for span, events in found.items()}


def _places(events: list[tuple[float, float, float]]) -> list[list[tuple[float, float, float]]]:
    """Events in groups, a new one wherever the road between two of them is longer than PLACE_M."""
    groups: list[list[tuple[float, float, float]]] = []
    for event in sorted(events):
        if groups and event[0] - groups[-1][-1][0] <= PLACE_M:
            groups[-1].append(event)
        else:
            groups.append([event])
    return groups


def main() -> None:
    from f1sim.track.catalog_v2 import CIRCUITS

    from .lap import GROUPS, group_of, ideal_lap, why_no_lap

    known = [c for c in CIRCUITS if why_no_lap(c) is None and real_laps(c)]
    if not known:
        print("No laps here (data/local/openf1). Fetch them with tools/fetch_more_laps.py.")
        return
    print("ours against real: mean error % (mean size) events; + means that ours takes longer")
    for name, spans, find in (("stops", SPANS_KMH, stops), ("driving out", OUT_KMH, exits)):
        print(name)
        found = {c: find(c, ideal_lap(c)) for c in known}
        for group in (*GROUPS, "all circuits"):
            cells = []
            for span in spans:
                miss = np.array([100 * (o / r - 1) for c in known if group in (group_of(c), "all circuits") for r, o in found[c][span]])
                cells.append(f"{span[0]}-{span[1]} {miss.mean():+5.1f} ({np.abs(miss).mean():4.1f}) {len(miss):3}" if len(miss)
                             else f"{span[0]}-{span[1]} -")
            print(f"  {group:17}" + "  ".join(cells))


if __name__ == "__main__":
    main()
