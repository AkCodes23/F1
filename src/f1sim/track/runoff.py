"""What lies beside the road: surfaces in bands, and the distance to the barrier. data/runoff, built by tools/build_runoff.py.

The data belongs to the roads of data/tracks_v2; like the pit lanes it is refused for any other layout.
(c) OpenStreetMap contributors, ODbL 1.0. How much is mapped and how much is an estimate: data/runoff/SOURCE.md.

Friction is that of a tyre on the surface itself, not a share of the asphalt's: loose or soft ground gives way, and a
better tyre does not change that. So an F1 car keeps a far smaller share of its grip there than a road car does.
[1] braked and rolling cars in a gravel bed: Sustainability 12 (2020) 1761, www.mdpi.com/2071-1050/12/5/1761:
    0.24 g rolling freely and 0.80 g with the brakes on (means, 40 to 78 km/h).
[2] P. Cenek et al., "Frictional Characteristics of Roadside Grass Types", saferroadsconference.com: locked wheels of a
    car at 40 km/h on dry rye-grass 0.37, on dry clover 0.21, wet 0.17 to 0.24; dry chip seal 0.70.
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
LEFT, RIGHT = 0, 1        # index of a side in the arrays below


@dataclass(frozen=True)
class Surface:
    friction: float | None  # of a tyre on this ground; None: the share of the road's grip below counts instead
    share: float            # of the road's grip
    rolling: float          # more rolling resistance than on the road, per newton of weight

    def __post_init__(self):
        if self.friction is not None and not 0 < self.friction < 3 or not 0 < self.share <= 1 or not 0 <= self.rolling < 1:
            raise ValueError(f"impossible surface: {self}")


SURFACES = {
    "asphalt": Surface(None, 0.95, 0.0),     # no rubber, some dust [E]
    "gravel": Surface(0.56, 1.0, 0.24),      # [1]: 0.80 - 0.24 for the tyres. Measured with road cars, so [E] for this one
    "grass": Surface(0.37, 1.0, 0.05),       # friction [2], dry rye-grass; rolling [E]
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
    out = tuple(a[nearest] for a in out)
    for a in out:
        a.setflags(write=False)
    return Beside(*out)
