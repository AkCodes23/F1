"""Where the fastest lap goes and brakes, and how a driven lap compares. No graphics here."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from f1sim.car.params import GRAVITY, HillsAlong, speed_profile

from .line import Line, racing_line

BRAKING_MARGIN = 1.0     # m/s^2 of slowing beyond what air and rolling resistance do alone
JOIN_M = 20.0            # braking zones closer than this are one
SMALLEST_DROP = 15 / 3.6 # m/s, a smaller slowdown is not worth a marker
PEDAL_ON = 10.0          # % brake that counts as braking
RELEASE_SAMPLES = 5      # the pedal must be up this long before the next press is a new braking point
SAME_ZONE_M = 120.0      # a driven point further than this from every ideal one has nothing to compare with


@dataclass(frozen=True)
class BrakingZone:
    start_s: float     # centreline distance
    length: float      # m along the line
    speed_from: float  # m/s
    speed_to: float


@dataclass(frozen=True, eq=False)
class Guide:
    line: Line
    speed: np.ndarray   # (N,) m/s
    phase: np.ndarray   # (N,) -1 braking, 0 cornering on part throttle, 1 full throttle
    braking: tuple[BrakingZone, ...]
    lap_s: float
    track_length: float


@lru_cache(maxsize=32)
def ideal_guide(track, car, road=None, line: Line | None = None) -> Guide:
    """`road`: adds hills, banking and DRS zones (dynamic car only). `line`: instead of the one of least curvature."""
    line = line or racing_line(track)
    hills = flap = None
    if road is not None:
        hills = HillsAlong(road, line)
        flap = road.drs[np.searchsorted(track.s, line.station_s, side="right") - 1]
    v, accel, seconds = speed_profile(line, car, flap, hills)
    coasting = np.array([car.speeding_up(x, 0.0) for x in v])
    flat_out = np.array([car.speeding_up(x, 1.0) for x in v])
    if hills is not None:
        accel = accel + GRAVITY * np.sin(hills.slope)  # what the pedals do, without the pull of the hill
    braking = accel < coasting - BRAKING_MARGIN
    phase = np.where(braking, -1, np.where(accel > 0.6 * flat_out, 1, 0))
    return Guide(line, v, phase, tuple(_zones(line, v, braking)), seconds, track.length)


def _zones(line: Line, v: np.ndarray, braking: np.ndarray) -> list[BrakingZone]:
    n, gap = len(v), line.length / len(v)
    if not braking.any() or braking.all():
        return []
    offset = int(np.flatnonzero(~braking)[0])  # start outside a zone so that none is cut in two
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.roll(braking, -offset), [0]])))
    runs: list[list[int]] = []
    for start, end in edges.reshape(-1, 2):
        if runs and (start - runs[-1][1]) * gap < JOIN_M:
            runs[-1][1] = end
        else:
            runs.append([start, end])
    zones = []
    for start, end in runs:
        a, b = (start + offset) % n, (end + offset) % n
        if v[a] - v[b] >= SMALLEST_DROP:
            zones.append(BrakingZone(float(line.station_s[a]), float((end - start) * gap), float(v[a]), float(v[b])))
    return sorted(zones, key=lambda z: z.start_s)


def braking_starts(brake: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Distances at which the driver went on the brakes. `brake` in percent, one value per sample."""
    on = np.asarray(brake) > PEDAL_ON
    fresh = [i for i in np.flatnonzero(on) if not on[max(0, i - RELEASE_SAMPLES): i].any()]
    return np.asarray(distance)[fresh]


def first_presses(guide: Guide, starts: np.ndarray) -> np.ndarray:
    """Which of these braking points, in driving order, open a corner. Later dabs in it are not comparable."""
    gaps = np.diff(np.asarray(starts), prepend=np.nan) % guide.track_length
    return ~(gaps <= SAME_ZONE_M)


def compare_braking(guide: Guide, at: float) -> float | None:
    """Metres later (+) or earlier (-) than the nearest ideal braking point; None if there is none near."""
    if not guide.braking:
        return None
    half = guide.track_length / 2
    gaps = np.array([(at - z.start_s + half) % guide.track_length - half for z in guide.braking])
    best = gaps[np.abs(gaps).argmin()]
    return float(best) if abs(best) <= SAME_ZONE_M else None
