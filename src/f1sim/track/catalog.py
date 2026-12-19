"""The circuits, their data files and the official lengths they are checked against."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import Track

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "tracks"


@dataclass(frozen=True)
class Circuit:
    title: str
    official_length_m: float  # official length of the layout that is in the data
    pole_s: float             # real qualifying pole on that layout, 2019 or 2020 season
    note: str = ""            # set when today's circuit differs from the data


CIRCUITS: dict[str, Circuit] = {
    "Monza": Circuit("Monza, Italy", 5793, 78.887),
    "Silverstone": Circuit("Silverstone, UK", 5891, 84.303),
    "Spa": Circuit("Spa-Francorchamps, Belgium", 7004, 101.252),
    "Suzuka": Circuit("Suzuka, Japan", 5807, 87.064),
    "Melbourne": Circuit("Albert Park, Melbourne", 5303, 80.486, "layout used to 2020 (now 5.278 km)"),
    "Catalunya": Circuit("Barcelona-Catalunya, Spain", 4655, 75.584, "layout with final chicane (now 4.657 km without it)"),
    "Budapest": Circuit("Hungaroring, Budapest", 4381, 73.447),
    "Spielberg": Circuit("Red Bull Ring, Spielberg", 4318, 62.939),
    "Sakhir": Circuit("Sakhir, Bahrain", 5412, 87.264),
    "YasMarina": Circuit("Yas Marina, Abu Dhabi", 5554, 95.246, "layout used to 2020 (now 5.281 km)"),
    "Montreal": Circuit("Gilles Villeneuve, Montreal", 4361, 70.240),
    "Austin": Circuit("COTA, Austin", 5513, 92.029),
}


def load_track(name: str) -> Track:
    if name not in CIRCUITS:
        raise KeyError(f"unknown circuit {name!r}; choose from {', '.join(CIRCUITS)}")
    # Columns: x, y, width to the right, width to the left
    data = np.loadtxt(DATA_DIR / f"{name}.csv", delimiter=",", comments="#")
    return Track.from_centreline(name, data[:, :2], data[:, 2], data[:, 3])
