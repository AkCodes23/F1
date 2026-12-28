"""Current layouts of the circuits with height, banking and DRS zones (data/tracks_v2, see SOURCE.md there).

CIRCUITS can be raced on: 23 of the 24 of 2025. WAITING has Las Vegas, for which every table is filled but whose width is a guess:
slow corners come out 15 to 24% too quick, and the rule-based driver laps 3% faster than the real pole. To race it, move its line
to CIRCUITS, its round into race/season.py and its name out of the tests that list WAITING.
A new circuit also needs tyres, tyre plans, wings, climate, pit lane, run-off and scenery.
The older `catalog` stays as it is: drivers were trained on it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import Track

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "tracks_v2"


@dataclass(frozen=True)
class Circuit:
    title: str
    official_length_m: float
    fastest_lap_s: float   # fastest real qualifying lap of 2023-2025, from data/reference/laps.json
    fastest_lap_year: int
    # (start, end) in metres from the start line; end < start when the zone runs over the line.
    # Where DRS was open on that lap: it ends where the driver braked. Good to about 20 m.
    drs_zones: tuple[tuple[float, float], ...]
    note: str = ""


# Stretch by stretch in data/tracks_v2/widths.json
OLDER = "edges measured on the older layout where the road is the same"
PHOTO = "edges measured on an aerial photo"
MAPPED = "edges from map and lanes, otherwise widths estimated from one FIA figure"
LINE_15 = "; start line good to about 15 m"
START_LINE = "widths estimated from one FIA figure" + LINE_15

CIRCUITS: dict[str, Circuit] = {
    "Monza": Circuit("Monza, Italy", 5793, 78.792, 2025,
        ((28, 786), (3111, 3837))),
    "Silverstone": Circuit("Silverstone, UK", 5891, 84.892, 2025,
        ((1321, 1863), (4220, 4942))),
    "Spa": Circuit("Spa-Francorchamps, Belgium", 7004, 100.562, 2025,
        ((1641, 2317), (6889, 275))),
    "Suzuka": Circuit("Suzuka, Japan", 5807, 86.983, 2025,
        ((5723, 618),)),
    "Melbourne": Circuit("Albert Park, Melbourne", 5278, 75.096, 2025,
        ((598, 973), (2590, 3263), (3566, 4069), (4909, 271)), "layout from 2022; " + OLDER),
    "Catalunya": Circuit("Barcelona-Catalunya, Spain", 4657, 71.383, 2024,
        ((3030, 3413), (4600, 748)), "layout from 2023, no final chicane; " + OLDER),
    "Budapest": Circuit("Hungaroring, Budapest", 4381, 74.89, 2025,
        ((744, 1047), (4251, 519))),
    "Spielberg": Circuit("Red Bull Ring, Spielberg", 4318, 63.971, 2025,
        ((586, 1303), (1531, 2100), (4131, 369)), "the real line leaves the road by up to 5 m near 3.8 km"),
    "Sakhir": Circuit("Sakhir, Bahrain", 5412, 89.165, 2024,
        ((1030, 1416), (2825, 3336), (5314, 601))),
    "YasMarina": Circuit("Yas Marina, Abu Dhabi", 5281, 82.207, 2025,
        ((1788, 2551), (2937, 3584)), "layout from 2021; turn 9 banked; " + OLDER),
    "Montreal": Circuit("Gilles Villeneuve, Montreal", 4361, 70.899, 2025,
        ((1506, 1919), (3043, 3807), (4040, 147))),
    "Austin": Circuit("COTA, Austin", 5513, 92.33, 2024,
        ((3016, 3634), (5467, 546))),
    "Monaco": Circuit("Monaco", 3337, 69.954, 2025,
        ((3069, 124),), START_LINE),
    "Singapore": Circuit("Marina Bay, Singapore", 4940, 89.158, 2025,
        ((1098, 1647), (3148, 3479), (3715, 4191), (4855, 317)), "layout from 2023; " + MAPPED + LINE_15),
    "Jeddah": Circuit("Jeddah Corniche, Saudi Arabia", 6174, 87.294, 2025,
        ((3720, 4227), (4739, 5456), (5901, 389)), "turn 13 banked; " + START_LINE),
    "Baku": Circuit("Baku, Azerbaijan", 6003, 100.203, 2023,
        ((760, 1413), (5555, 209)), MAPPED + LINE_15),
    "Shanghai": Circuit("Shanghai, China", 5451, 90.641, 2025,
        ((3968, 4657), (5302, 480)), "the real line leaves the road by up to 4 m"),
    "MexicoCity": Circuit("Hermanos Rodriguez, Mexico City", 4304, 75.586, 2025,
        ((184, 1065), (1492, 1931), (3189, 3566)), "start line good to about 15 m"),
    "SaoPaulo": Circuit("Interlagos, Sao Paulo", 4309, 69.511, 2025,
        ((832, 1290), (3829, 223))),
    "Imola": Circuit("Imola, Italy", 4909, 74.67, 2025,
        ((4884, 806),), START_LINE),
    "Lusail": Circuit("Lusail, Qatar", 5419, 79.387, 2025,
        ((5389, 620),), START_LINE),
    "Miami": Circuit("Miami, USA", 5412, 86.204, 2025,
        ((2313, 3049), (4190, 4805), (5349, 306)), PHOTO + " but for the pit straight and under the motorway" + LINE_15),
    "Zandvoort": Circuit("Zandvoort, Netherlands", 4259, 68.662, 2025,
        ((2641, 3022), (3637, 234)), "height and banking from the AHN survey; " + PHOTO + LINE_15),
}

WAITING: dict[str, Circuit] = {
    "LasVegas": Circuit("Las Vegas, USA", 6201, 92.312, 2024,
        ((772, 1448), (4367, 5076)), "width not published; slow corners about 15% too quick; " + START_LINE),
}


def load_track_v2(name: str) -> tuple[Track, np.ndarray, np.ndarray]:
    """The track, its height in metres above the start line and its banking in degrees, at `track.s`.

    Banking is positive where the left edge is higher, so a banked left-hand bend is negative.
    """
    if name not in CIRCUITS and name not in WAITING:
        raise KeyError(f"unknown circuit {name!r}; choose from {', '.join([*CIRCUITS, *WAITING])}")
    # Columns: x, y, width to the right, width to the left, height, banking
    data = np.loadtxt(DATA_DIR / f"{name}.csv", delimiter=",", comments="#")
    track = Track.from_centreline(name, data[:, :2], data[:, 2], data[:, 3])
    step = np.hypot(*(np.roll(data[:, :2], -1, axis=0) - data[:, :2]).T)
    at = np.concatenate([[0.0], np.cumsum(step)[:-1]]) * track.length / step.sum()
    z, banking = (np.interp(track.s, at, data[:, k], period=track.length) for k in (4, 5))
    z.setflags(write=False)
    banking.setflags(write=False)
    return track, z, banking
