"""What a car drives on: a circuit plus its hills, banking, kerbs and DRS zones.

The dynamic car gets the current layouts (catalog_v2). The simple car keeps the older flat ones, because
the drivers trained with it know those; circuits that have no older version it drives in their current layout,
without the hills.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import savgol_filter

from . import catalog, catalog_v2
from .mesh import KERB_CURVATURE, KERB_WIDTH_M
from .model import Track

SMOOTH_M = 60.0      # heights come from a real car's position log; crests need them smooth
KERB_GRIP = 0.95     # share of the asphalt's grip, estimate
GRASS_GRIP = 0.50    # estimate; many circuits have asphalt run-off instead, which this does not know

# Where race walls stand along the lines on most of the lap. A car's centre may come 1 m closer to a line than to a wall.
WALLED = ("Monaco", "Singapore", "Jeddah", "Baku", "LasVegas")
HALF_CAR_M = 1.0     # half of the 2 m that the rules allow [R]

ONLY_CURRENT = {name: c for name, c in catalog_v2.CIRCUITS.items() if name not in catalog.CIRCUITS}


@dataclass(frozen=True, eq=False)
class Road:
    track: Track
    height: np.ndarray  # m above the start line
    slope: np.ndarray   # rad, + = climbing in the driving direction
    crest: np.ndarray   # 1/m, change of slope per metre: + in a dip, - over a crest
    bank: np.ndarray    # rad, + = left edge higher
    kerb: np.ndarray    # bool, there is a kerb beyond the white lines here
    drs: np.ndarray     # bool, inside a DRS zone


def circuits(car) -> dict:
    """Name -> Circuit for every circuit this car can drive."""
    return catalog_v2.CIRCUITS if car.dynamic else catalog.CIRCUITS | ONLY_CURRENT


def reference_lap(name: str, car) -> float:
    """Real lap to compare with: the fastest of 2023-2025, or pole of 2019-20 on an older layout."""
    circuit = circuits(car)[name]
    return circuit.pole_s if hasattr(circuit, "pole_s") else circuit.fastest_lap_s


def least_margin(name: str, margin: float) -> float:
    """`margin` (m from the car's centre to the white line), but between walls the whole car stays inside the line [P].

    The wall stands behind the line, how far is not known: half a metre would let the car come so much closer [E]."""
    return max(margin, HALF_CAR_M) if name in WALLED else margin


def load_road(name: str, car) -> Road:
    return _load(name, bool(car.dynamic))


@lru_cache(maxsize=None)
def _load(name: str, current: bool) -> Road:
    if not current and name in ONLY_CURRENT:
        return flattened(_load(name, True))
    if not current:
        track = catalog.load_track(name)
        flat = np.zeros(len(track.s))
        return Road(track, flat, flat, flat, flat, _kerbs(track), np.zeros(len(flat), dtype=bool))
    track, z, banking = catalog_v2.load_track_v2(name)
    step = track.length / len(z)
    window = int(SMOOTH_M / step) // 2 * 2 + 1
    height = savgol_filter(z, window, 2, mode="wrap")
    slope = np.arctan((np.roll(height, -1) - np.roll(height, 1)) / (2 * step))
    crest = (np.roll(height, -1) - 2 * height + np.roll(height, 1)) / step**2
    drs = np.zeros(len(z), dtype=bool)
    for start, end in catalog_v2.CIRCUITS[name].drs_zones:
        drs |= (track.s >= start) & (track.s < end) if start < end else (track.s >= start) | (track.s < end)
    return Road(track, height, slope, crest, np.radians(banking), _kerbs(track), drs)


def _kerbs(track: Track) -> np.ndarray:
    return np.abs(track.curvature) > KERB_CURVATURE


def flattened(road: Road) -> Road:
    """The same road without hills, banking or DRS zones, to study the car alone."""
    flat = np.zeros(len(road.slope))
    return Road(road.track, flat, flat, flat, flat, road.kerb, np.zeros(len(flat), dtype=bool))


__all__ = ["GRASS_GRIP", "KERB_GRIP", "KERB_WIDTH_M", "Road", "circuits", "flattened", "least_margin", "load_road", "reference_lap"]
