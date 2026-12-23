"""Where the pit lane of each circuit really runs: data/pit_lanes, built by tools/build_pit_lanes.py; without it data/pit_lanes_osm.

data/pit_lanes needs recordings that may not be published. data/pit_lanes_osm is in the repository: the same course from the map,
with limit lines and boxes that are estimates; without Melbourne and Monaco, where the map has no whole lane.

The data belongs to the roads of data/tracks_v2. An older layout has other coordinates, so a track is compared with the
road that the lane was built for, and not only by its name.
(c) OpenStreetMap contributors, ODbL 1.0. Which values are measured and which are estimates: data/pit_lanes/SOURCE.md.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from f1sim.track.model import Track

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "pit_lanes"
MAP_DIR = DATA_DIR.with_name("pit_lanes_osm")
SAME_ROAD_M = 0.5


@dataclass(frozen=True, eq=False)
class RealLane:
    """Middle of the fast lane every metre or so. Distances are metres along it."""
    xy: np.ndarray
    tunnel: np.ndarray       # bool per point
    side: int                # +1 left of the road, -1 right
    garage_side: int         # +1 left of the lane, -1 right
    limit_kmh: float
    limit_start: float
    limit_end: float
    boxes_middle: float

    def __post_init__(self):
        if {self.side, self.garage_side} - {-1, 1} or len(self.xy) != len(self.tunnel):
            raise ValueError("a lane needs a side of +1 or -1 and one tunnel flag for every point")
        if not 0 <= self.limit_start < self.boxes_middle < self.limit_end:
            raise ValueError("the boxes must lie between the two limit lines")


@lru_cache(maxsize=1)
def _book() -> dict:
    """What is known of each lane, with the folder of its course: the measured one where it is there."""
    book = {}
    for folder in (MAP_DIR, DATA_DIR):
        path = folder / "lanes.json"
        if path.exists():
            book |= {name: about | {"folder": folder} for name, about in json.loads(path.read_text(encoding="utf8")).items()}
    return book


@lru_cache(maxsize=None)
def _read(name: str) -> RealLane:
    about = _book()[name]
    rows = np.genfromtxt(about["folder"] / f"{name}.csv", delimiter=",", comments="#", usecols=(0, 1, 3), encoding="utf8")
    return RealLane(rows[:, :2], rows[:, 2] > 0, about["side"], about["garage_side"], about["limit_kmh"],
                    about["limit_start_m"], about["limit_end_m"], about["boxes_middle_m"])


def real_lane(track: Track) -> RealLane | None:
    """The lane of this very road, or None where it is not known."""
    if track.name not in _book():
        return None
    road = _book()[track.name]["road"]
    spots = np.array([track.pose_at(track.length * k / 4, 0.0)[:2] for k in range(4)])
    if abs(track.length - road["length_m"]) > SAME_ROAD_M or np.abs(spots - road["quarters"]).max() > SAME_ROAD_M:
        return None
    return _read(track.name)


def measured(name: str) -> bool:
    """Whether the limit lines and boxes come from real stops and are no estimates."""
    return _book().get(name, {}).get("folder") == DATA_DIR
