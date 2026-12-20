"""What the surroundings of each circuit look like. Colours are RGB 0..1."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    grass: tuple            # main ground colour
    trees: int
    tree_kind: str          # conifer, broadleaf or palm
    buildings: int
    building_height: tuple  # m, (low, high)
    hill_height: float      # m
    hill_colour: tuple = (0.27, 0.37, 0.27)
    horizon: tuple = (0.80, 0.87, 0.93)
    zenith: tuple = (0.22, 0.45, 0.78)
    clouds: float = 0.45
    street: bool = False    # walls and buildings close to the road, pavement instead of grass
    runoff: tuple | None = None   # colour of painted asphalt beside the road; None: bare asphalt
    mounds: int = 0         # dunes or grassy knolls near the road
    mound_colour: tuple = (0.62, 0.60, 0.42)
    arena: bool = False     # a large oval stadium, as near to the circuit as there is room


GREEN, LUSH, DRY, SAND = (0.33, 0.47, 0.20), (0.26, 0.43, 0.19), (0.50, 0.49, 0.27), (0.76, 0.65, 0.47)
PAVEMENT = (0.46, 0.46, 0.47)
DESERT = {"hill_colour": (0.62, 0.52, 0.38), "horizon": (0.92, 0.87, 0.78), "zenith": (0.30, 0.52, 0.80), "clouds": 0.08}

THEMES: dict[str, Theme] = {
    "Monza": Theme(LUSH, 2600, "broadleaf", 25, (7, 16), 260),
    "Silverstone": Theme(GREEN, 700, "broadleaf", 45, (6, 14), 70, clouds=0.75),
    "Spa": Theme(LUSH, 3200, "conifer", 18, (6, 12), 380, (0.17, 0.29, 0.20), clouds=0.75),
    "Suzuka": Theme(GREEN, 1700, "broadleaf", 60, (6, 24), 420),
    "Melbourne": Theme(GREEN, 1500, "broadleaf", 110, (15, 130), 60),
    "Catalunya": Theme(DRY, 1000, "broadleaf", 55, (6, 20), 520, (0.40, 0.42, 0.30), clouds=0.25),
    "Budapest": Theme(DRY, 1300, "broadleaf", 30, (6, 14), 240),
    "Spielberg": Theme(LUSH, 1900, "conifer", 22, (6, 12), 1000, (0.20, 0.32, 0.23)),
    "Sakhir": Theme(SAND, 260, "palm", 35, (6, 22), 90, **DESERT),
    "YasMarina": Theme(SAND, 700, "palm", 110, (18, 150), 40, **DESERT),
    "Montreal": Theme(GREEN, 1600, "broadleaf", 100, (15, 120), 130),
    "Austin": Theme(DRY, 900, "broadleaf", 35, (6, 18), 110, clouds=0.30),
    "Monaco": Theme(DRY, 350, "palm", 330, (12, 45), 620, (0.42, 0.45, 0.38), clouds=0.15, street=True),
    "Singapore": Theme(LUSH, 900, "palm", 200, (20, 170), 60, clouds=0.55, street=True),
    "Jeddah": Theme(SAND, 450, "palm", 130, (8, 50), 50, street=True, **DESERT),
    "Baku": Theme(DRY, 450, "broadleaf", 280, (12, 55), 260, (0.50, 0.45, 0.35), clouds=0.20, street=True),
    "Shanghai": Theme(GREEN, 1900, "broadleaf", 130, (15, 120), 30, horizon=(0.84, 0.87, 0.89), clouds=0.65),
    "MexicoCity": Theme(DRY, 1500, "broadleaf", 260, (8, 45), 1500, (0.36, 0.40, 0.38), horizon=(0.84, 0.86, 0.87), clouds=0.40, arena=True),
    "SaoPaulo": Theme(LUSH, 1500, "broadleaf", 330, (10, 60), 160, clouds=0.60),
    "Imola": Theme(LUSH, 2400, "broadleaf", 70, (7, 18), 420, mounds=26, mound_colour=(0.25, 0.41, 0.18)),
    "Lusail": Theme(SAND, 480, "palm", 90, (12, 150), 20, arena=True, **DESERT),
    "Miami": Theme(LUSH, 1300, "palm", 110, (8, 45), 5, clouds=0.45, runoff=(0.10, 0.66, 0.70), arena=True),
    "LasVegas": Theme(SAND, 350, "palm", 230, (12, 140), 500, street=True, **DESERT),
    "Zandvoort": Theme((0.54, 0.54, 0.33), 420, "broadleaf", 60, (6, 25), 45, (0.60, 0.58, 0.42), clouds=0.65, mounds=170, mound_colour=(0.70, 0.65, 0.45)),
}
