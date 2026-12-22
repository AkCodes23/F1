"""Where kerbs lie, of which kind, and how high they are: data/runoff/kerbs.json, one source for the physics and the picture.

Only the corrected car drives on them (sim/runoff.py hands them out); "f1" and "f1-2025" keep the old ones, 3 cm high on both
sides wherever a bend is sharper than 150 m (track/road.py). FIA names four profiles and their heights [R]. Which circuit has
which one where is published for few corners: each entry of the file carries its own mark. For the rest FIA's advice for each
profile stands at exits, negative ones, and apexes keep the height all kerbs had before (3 cm): bevelled ones of 5 cm would be FIA's
advice, but as a mere guess they broke the suspension of cars that drove as usual (Silverstone, 0.1 lost per car in 3 laps).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .model import Track
from .runoff import LEFT, RIGHT, load_runoff

FILE = Path(__file__).resolve().parents[3] / "data" / "runoff" / "kerbs.json"
STEP_M = 0.05                         # of the table of heights
TIGHT = 1 / 150                       # 1/m: a sharper bend has kerbs, as before
LEAST_TURN = np.radians(8.0)          # a bend that turns less has none [E]
SMOOTH_STATIONS, JOIN_M = 2, 15.0     # bends to the same side this near each other share their kerbs [E]
APEX_MORE_M = 5.0                     # the inner kerb begins before the bend and ends behind it by this [E]
EXIT_AFTER_M = 30.0                   # the outer kerb runs from the sharpest point to this far behind the bend [E]
TAPER_M = 6.0                         # length in which a kerb rises at its ends [E]
SIDES = {"left": (LEFT,), "right": (RIGHT,), "both": (LEFT, RIGHT), "apex": ()}


@dataclass(frozen=True, eq=False)
class KerbTypes:
    names: tuple[str, ...]
    profiles: tuple[np.ndarray, ...]   # (points, 2): m beyond the line, m above the road
    colours: tuple[str, ...]
    heights: np.ndarray                # (types, steps of STEP_M) m
    width: np.ndarray                  # m beyond the line where the kerb ends


@dataclass(frozen=True, eq=False)
class Kerbs:
    """Per station and side (LEFT, RIGHT)."""
    kind: np.ndarray                   # number of the type; 0 is "none"
    size: np.ndarray                   # 0..1, share of the full height: less at both ends


@lru_cache(maxsize=1)
def _book() -> dict:
    return json.loads(FILE.read_text(encoding="utf8"))


@lru_cache(maxsize=1)
def kerb_types() -> KerbTypes:
    book = _book()["types"]
    names = tuple(book)
    if names[0] != "none" or book["none"]["profile"]:
        raise ValueError("the first type of kerb must be an empty 'none'")
    profiles = tuple(np.array(book[k]["profile"], dtype=float).reshape(-1, 2) for k in names)
    for name, profile in zip(names, profiles):
        if len(profile) and (profile[0].any() or (np.diff(profile[:, 0]) <= 0).any() or np.abs(profile[:, 1]).max() > 0.15):
            raise ValueError(f"impossible profile of kerb {name!r}")
    width = np.array([p[-1, 0] if len(p) else 0.0 for p in profiles])
    at = np.arange(int(np.ceil(width.max() / STEP_M)) + 2) * STEP_M
    heights = np.stack([np.interp(at, p[:, 0], p[:, 1], right=0.0) if len(p) else 0 * at for p in profiles])
    return KerbTypes(names, profiles, tuple(book[k]["colour"] for k in names), heights, width)


@lru_cache(maxsize=32)
def load_kerbs(track: Track) -> Kerbs | None:
    """The kerbs of this very road, or None where data/runoff does not know it."""
    circuit = _book()["circuits"].get(track.name)
    if circuit is None or load_runoff(track) is None:
        return None
    number = kerb_types().names.index
    kind = np.zeros((len(track.s), 2), dtype=np.int64)
    found = bends(track)
    for outer in (True, False):       # an apex wins over the exit of the bend before it
        for start, sharpest, end, inside in found:
            if outer:
                kind[_between(track, sharpest, end + EXIT_AFTER_M), 1 - inside] = number(circuit["exit"])
            else:
                kind[_between(track, start - APEX_MORE_M, end + APEX_MORE_M), inside] = number(circuit["apex"])
    for place in circuit["places"]:
        here = _between(track, place["from"], place["to"])
        if place["side"] == "apex":
            k = np.flatnonzero(here)
            k = k[np.abs(track.curvature[k]) > TIGHT]
            kind[k, np.where(track.curvature[k] > 0, LEFT, RIGHT)] = number(place["type"])
        for side in SIDES[place["side"]]:
            kind[here, side] = number(place["type"])
    size = np.column_stack([_taper(kind[:, side], track.length / len(track.s)) for side in (LEFT, RIGHT)])
    for a in (kind, size):
        a.setflags(write=False)
    return Kerbs(kind, size)


def bends(track: Track) -> list[tuple[float, float, float, int]]:
    """(start, sharpest point, end, inner side) in m of every bend that has kerbs."""
    bent = gaussian_filter1d(track.curvature, SMOOTH_STATIONS, mode="wrap")
    way, n, step = np.sign(bent) * (np.abs(bent) > TIGHT), len(bent), track.length / len(bent)
    if not way.any() or (way != 0).all():
        return []
    origin = int(np.flatnonzero(way == 0)[0])
    way, pieces = np.roll(way, -origin), []
    for i in np.flatnonzero((way != 0) & (way != np.roll(way, 1))):
        end = i + int(np.argmax(np.append(way[i:] != way[i], True)))
        if pieces and pieces[-1][2] == way[i] and (i - pieces[-1][1]) * step < JOIN_M:
            pieces[-1][1] = end
        else:
            pieces.append([i, end, way[i]])
    found = []
    for first, end, side in pieces:
        k = (np.arange(first, end) + origin) % n
        if np.abs(bent[k]).sum() * step >= LEAST_TURN:
            sharpest = first + int(np.argmax(np.abs(bent[k])))
            found.append(tuple((float(j) + origin) * step for j in (first, sharpest, end - 1)) + (LEFT if side > 0 else RIGHT,))
    return found


def _between(track: Track, start: float, end: float) -> np.ndarray:
    return (track.s - start) % track.length <= end - start


def _taper(kind: np.ndarray, step: float) -> np.ndarray:
    """1 along a kerb, falling to a step above 0 where it begins, ends or becomes another one."""
    most = max(int(round(TAPER_M / step)), 1)
    size = np.where(kind > 0, 1.0, 0.0)
    for k in range(1, most):
        for way in (k, -k):
            size = np.where(np.roll(kind, way) != kind, np.minimum(size, (k + 0.0) / most), size)
    return np.where(kind > 0, size, 0.0)
