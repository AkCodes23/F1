"""Starting grid: 16 slots (8 teams of two) in two staggered columns on any circuit.

FIA 2026 Sporting Regulations B5.1 (issue 4): staggered 1 x 1, rows 16 m apart, so 8 m from one
position to the next.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from f1sim.track.model import Track

CARS = 16
SLOT_SPACING_M = 8.0
FIRST_GAP_M = 3.0       # ESTIMATE: pole car's nose to the start line
EDGE_MARGIN_M = 0.8     # ESTIMATE: road left free beside the car
MAX_OFFSET_M = 4.0      # ESTIMATE: the columns do not spread further on very wide roads
CAR_LENGTH_M, CAR_WIDTH_M = 5.6, 2.0
CORNER_TURN, CORNER_LENGTH_M = np.radians(15), 60.0  # turning this much over this length is a corner

# Metres from the finish line (s = 0) forward to the start line: laps x lap length minus official race
# distance, 2019 figures, and 2025 ones from Shanghai on. Without it the grid would stand in the last corner at several circuits.
# Race distances from the Wikipedia pages of those races. Assumes s = 0 in the data is the finish line.
START_LINE_OFFSET_M: dict[str, float] = {
    "Monza": 309.0, "Silverstone": 134.0, "Spa": 124.0, "Suzuka": 300.0, "Catalunya": 126.0,
    "Budapest": 40.0, "Spielberg": 126.0, "Sakhir": 246.0, "YasMarina": 115.0, "Austin": 323.0,
    "Shanghai": 190.0, "MexicoCity": 230.0, "SaoPaulo": 60.0, "Imola": 216.0, "Lusail": 272.0, "Miami": 158.0,
    "LasVegas": 92.0, "Zandvoort": 61.0,
}


@dataclass(frozen=True, eq=False)
class Grid:
    """Slot 0 is pole. Positions are car centres."""
    s: np.ndarray
    lateral: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    distance: np.ndarray  # metres past the finish line, negative behind it: the start value for race order


def start_line(track: Track) -> float:
    """Arc length of the start line. Circuits that are not in the table use the finish line."""
    return START_LINE_OFFSET_M.get(track.name, 0.0)


def starting_grid(track: Track, cars: int = CARS, pole_side: str | None = None,
                  start_line_s: float | None = None, first_gap: float = FIRST_GAP_M,
                  spacing: float = SLOT_SPACING_M, length: float = CAR_LENGTH_M,
                  width: float = CAR_WIDTH_M) -> Grid:
    """Slots for `cars` cars, each fully on the road. Raises ValueError if one cannot fit.

    `pole_side`: "left" or "right". By default the outside of the first corner, where the racing
    line normally runs (an assumption; the real side is chosen per circuit).
    """
    if pole_side not in (None, "left", "right"):
        raise ValueError(f"pole_side must be 'left' or 'right', not {pole_side!r}")
    line = start_line(track) if start_line_s is None else start_line_s
    pole = {"left": 1, "right": -1}[pole_side] if pole_side else -first_corner_side(track, line)
    distance = line - first_gap - length / 2 - spacing * np.arange(cars)
    side = np.where(np.arange(cars) % 2 == 0, pole, -pole)
    lateral = np.array([_fit(track, d, k, length, width) for d, k in zip(distance, side)])
    x, y, heading = np.array([track.pose_at(d, offset) for d, offset in zip(distance, lateral)]).T
    return Grid(distance % track.length, lateral, x, y, heading, distance)


def first_corner_side(track: Track, line: float) -> int:
    """+1 if the first corner after the start line turns left, -1 if right."""
    step = track.length / len(track.s)
    ahead = np.argsort((track.s - line) % track.length)
    turned = np.convolve(track.curvature[ahead] * step, np.ones(int(CORNER_LENGTH_M / step)), mode="valid")
    corner = np.flatnonzero(np.abs(turned) > CORNER_TURN)
    return int(np.sign(turned[corner[0]])) if len(corner) else 1


def _fit(track: Track, distance: float, side: int, length: float, width: float) -> float:
    """Largest offset on this side, up to the maximum, with the whole car on the road."""
    s = distance % track.length
    right, left = track.widths_at(s)
    offset = min((left if side > 0 else right) - width / 2 - EDGE_MARGIN_M, MAX_OFFSET_M)
    while offset >= width / 2:
        if _on_road(track, s, side * offset, length, width):
            return side * offset
        offset -= 0.1
    raise ValueError(f"{track.name}: no room for a grid slot at s = {s:.0f} m")


def _on_road(track: Track, s: float, lateral: float, length: float, width: float) -> bool:
    x, y, heading = track.pose_at(s, lateral)
    c, n = np.cos(heading), np.sin(heading)
    return all(track.project(x + a * c - b * n, y + a * n + b * c, hint_s=s).on_track
               for a in (-length / 2, 0.0, length / 2) for b in (-width / 2, width / 2))
