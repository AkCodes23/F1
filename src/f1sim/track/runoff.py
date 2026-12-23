"""What lies beside the road: surfaces in bands, and the distance to the barrier. data/runoff, built by tools/build_runoff.py.

The data belongs to the roads of data/tracks_v2; like the pit lanes it is refused for any other layout.
(c) OpenStreetMap contributors, ODbL 1.0. How much is mapped and how much is an estimate: data/runoff/SOURCE.md.

Friction is that of a tyre on the surface itself, not a share of the asphalt's: loose or soft ground gives way, and a
better tyre does not change that. So an F1 car keeps a far smaller share of its grip there than a road car does.
[1] braked and rolling cars in a gravel bed: Sustainability 12 (2020) 1761, www.mdpi.com/2071-1050/12/5/1761, table 2:
    11 coasting tests from 46 km/h (mean) lost 0.242 g on average and 0.431 g at most, 4 braked ones 0.80 g on average.
[2] P. Cenek et al., "Frictional Characteristics of Roadside Grass Types", saferroadsconference.com, table 4: locked wheels
    of a car at 40 km/h on dry rye-grass 0.36 to 0.38, on dry clover 0.21; wet 0.21 to 0.24 and 0.17.
[3] J. S. Baker, Traffic Accident Investigation Manual (1975), table quoted in "Pavement skid resistance", saferroadsconference.com:
    loose gravel dry 0.40 to 0.70, wet 0.45 to 0.75; wet meadow 0.15 to 0.20. Water does not make gravel slippery.
[4] FIA report on M. Schumacher's accident at Silverstone in 1999, atlasf1.com/news/1999/1438.htm: from 204 km/h with locked
    front wheels, 1.3 g when leaving the tarmac, 1.1 g on average in the gravel, 107 km/h at the tyres. A check, not a source
    of the numbers below: tests/test_gravel.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .model import Track

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "runoff"
STEP_M = 5.0              # between two places of the data
MOST_BANDS = 5
SAME_ROAD_M = 0.5
LEAST_BARRIER_M = 1.5     # a mapped barrier is no nearer: the width of the road is no better known than this [E]
VERGE_M = 1.0             # beyond the line the asphalt goes on this far at least, see SOURCE.md [E]
LEFT, RIGHT = 0, 1        # index of a side in the arrays below


@dataclass(frozen=True)
class Surface:
    friction: float | None  # of a tyre on this ground; None: the share of the road's grip below counts instead
    share: float            # of the road's grip
    rolling: float          # more rolling resistance than on the road, per newton of weight, at speed
    wet: float | None = None      # friction when thoroughly wet; None: as dry. Asphalt gets its film from sim/weather.py
    settled: float | None = None  # rolling resistance of a wheel that has all but stopped and sunk in; None: as `rolling`

    def __post_init__(self):
        frictions = [f for f in (self.friction, self.wet) if f is not None]
        rollings = [self.rolling, self.at_rest]
        if not all(0 < f < 3 for f in frictions) or not 0 < self.share <= 1 or not all(0 <= r < 1 for r in rollings):
            raise ValueError(f"impossible surface: {self}")
        if self.friction is None and self.wet is not None:
            raise ValueError("a share of the road's grip has no friction of its own when wet")

    @property
    def at_rest(self) -> float:
        return self.rolling if self.settled is None else self.settled


SINK_MPS = 2.5            # m/s: the resistance goes from `settled` to `rolling` as 1 - exp(-v / SINK_MPS) [E]
SURFACES = {
    "asphalt": Surface(None, 0.95, 0.0),     # no rubber, some dust [E]
    # [1]: 0.80 - 0.24 for the tyres; the peak at the end of a coasting test, and a figure at speed that gives its mean, both
    # without the 0.016 of a road car's own resistance [F]. Measured with road cars, so [E] for this one; wet [3]
    "gravel": Surface(0.56, 1.0, 0.214, wet=0.61, settled=0.415),
    "grass": Surface(0.37, 1.0, 0.05, wet=0.225),   # friction [2], rye-grass; rolling [E]
}
NAMES = tuple(SURFACES)


@dataclass(frozen=True, eq=False)
class Beside:
    """Per station of the track and side (LEFT, RIGHT). Distances are m beyond the edge of the road."""
    surface: np.ndarray       # (n, 2, MOST_BANDS) index into NAMES
    until: np.ndarray         # (n, 2, MOST_BANDS) outer edge of each band; the last one has no end
    barrier: np.ndarray       # (n, 2)
    surface_mapped: np.ndarray  # (n, 2) bool, else an estimate
    barrier_mapped: np.ndarray


def road_key(track: Track) -> dict:
    """What tells one layout from another."""
    quarters = [[round(float(v), 3) for v in track.pose_at(track.length * k / 4, 0.0)[:2]] for k in range(4)]
    return {"length_m": round(track.length, 3), "quarters": quarters}


@lru_cache(maxsize=1)
def about() -> dict:
    """Per circuit: how much is mapped, and the road it belongs to."""
    path = DATA_DIR / "circuits.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


@lru_cache(maxsize=32)
def load_runoff(track: Track) -> Beside | None:
    """What lies beside this very road, or None where it is not known."""
    if track.name not in about():
        return None
    ours, theirs = road_key(track), about()[track.name]["road"]
    if (abs(ours["length_m"] - theirs["length_m"]) > SAME_ROAD_M
            or np.abs(np.subtract(ours["quarters"], theirs["quarters"])).max() > SAME_ROAD_M):
        return None
    return _read(track)


def _at_this_width(track, width, surface, until, barrier, ground, wall) -> tuple:
    """What the map has stays where it is when the road has become wider or narrower since the file was built (`width`: m from
    the centreline to the edge then). Published and estimated distances count from the edge and move with it."""
    moved = width - np.column_stack([track.w_left, track.w_right])
    if np.abs(moved).max() < 0.05:    # rounding of the file
        return surface, until, barrier, ground, wall
    barrier = np.where(wall, np.maximum(barrier + moved, LEAST_BARRIER_M), barrier)
    least = VERGE_M + 0.3 * np.arange(MOST_BANDS)
    until = np.where(ground[:, :, None], np.maximum(until + moved[:, :, None], least), until)
    return surface, until, barrier, ground, wall


def _read(track: Track) -> Beside:
    rows = [line.split(",") for line in (DATA_DIR / f"{track.name}.csv").read_text(encoding="utf8").splitlines() if line[0] != "#"]
    half = len(rows) // 2
    nearest = np.round(track.s / track.length * half).astype(int) % half
    table = [[rows[side * half + k] for side in (LEFT, RIGHT)] for k in range(half)]
    cells = np.array(table, dtype=object)
    surface = np.zeros((half, 2, MOST_BANDS), dtype=np.int64)
    until = np.full((half, 2, MOST_BANDS), np.inf)
    for k in range(half):
        for side in (LEFT, RIGHT):
            row = cells[k, side]
            count = sum(bool(name) for name in row[2:2 + 2 * MOST_BANDS:2])
            for band in range(MOST_BANDS):
                last = min(band, count - 1)
                surface[k, side, band] = NAMES.index(row[2 + 2 * last])
                if band < count - 1:
                    until[k, side, band] = float(row[3 + 2 * band])
    out = (surface, until, cells[:, :, -3].astype(float), cells[:, :, -2] == "osm", cells[:, :, -1] == "osm")
    out = _at_this_width(track, cells[:, :, -4].astype(float)[nearest], *(a[nearest] for a in out))
    for a in out:
        a.setflags(write=False)
    return Beside(*out)
