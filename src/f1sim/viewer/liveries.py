"""The teams and their colours, as data for any viewer.

TEAMS are eight teams, for fields of up to 16 cars. LIVERIES are eleven invented
ones for a full grid: no name, colour scheme, number or logo of theirs is meant to be that of a real team or sponsor.
The body colours are spread over lightness and over blue-yellow, the two differences that people with red-green
colour blindness see as well as everyone else. The second car of a team carries a light marker on its roll hoop.
"""
from __future__ import annotations

from dataclasses import dataclass

from f1sim.race.teams import team_count

PATTERNS = ("spine", "nose", "sweep", "halves", "bands", "tail")  # drawn by godot/shaders/livery.gdshader
SHAPES = ("disc", "shield", "diamond", "hexagon")  # of the emblem that emblems.py draws where there is no logo
WHITE, INK = (255, 255, 255), (14, 14, 18)


@dataclass(frozen=True)
class Livery:
    team: str
    code: str       # three letters for the timing tower
    body: tuple[int, int, int]     # sRGB 0..255
    accent: tuple[int, int, int]
    text: tuple[int, int, int]     # number on the body colour
    pattern: str
    numbers: tuple[int, int]
    shape: str = "disc"

    def __post_init__(self):
        if self.pattern not in PATTERNS:
            raise ValueError(f"{self.team}: unknown pattern {self.pattern!r}")
        if self.shape not in SHAPES:
            raise ValueError(f"{self.team}: unknown shape {self.shape!r}")
        if len(self.code) != 3 or self.numbers[0] == self.numbers[1]:
            raise ValueError(f"{self.team}: needs a three-letter code and two different numbers")


LIVERIES: tuple[Livery, ...] = (
    Livery("Northlight Works", "NLW", (244, 240, 230), (0, 130, 140), INK, "sweep", (13, 52), "hexagon"),
    Livery("Obsidian Arc", "OBA", (14, 14, 18), (190, 160, 240), WHITE, "spine", (29, 70)),
    Livery("Marigold Motor Club", "MMC", (242, 200, 40), (80, 40, 140), INK, "nose", (35, 86), "shield"),
    Livery("Coppergate", "CPG", (168, 92, 32), (245, 225, 190), WHITE, "bands", (19, 64), "diamond"),
    Livery("Vintner Racing", "VIN", (120, 28, 48), (150, 205, 235), WHITE, "halves", (38, 91)),
    Livery("Tideline", "TDL", (140, 200, 240), (90, 50, 30), INK, "tail", (25, 73), "shield"),
    Livery("Deepwater Nine", "DWN", (45, 90, 215), (190, 225, 120), WHITE, "sweep", (9, 59), "diamond"),
    Livery("Nocturne", "NOC", (58, 30, 120), (255, 150, 40), WHITE, "bands", (42, 68), "hexagon"),
    Livery("Orchid House", "ORH", (205, 105, 170), (15, 70, 55), INK, "spine", (33, 84)),
    Livery("Juniper Field", "JNF", (170, 210, 130), (25, 40, 90), INK, "halves", (17, 56), "diamond"),
    Livery("Fernhollow", "FRN", (0, 120, 96), (250, 170, 150), WHITE, "nose", (48, 95), "shield"),
)

TEAMS: tuple[Livery, ...] = LIVERIES[:8]   # a smaller field has eight teams; this copy has no real ones


def badges(n_cars: int) -> tuple[Livery, ...]:
    """The teams of a field of this size, as race/teams.py pairs the cars."""
    return TEAMS if team_count(n_cars) == len(TEAMS) else LIVERIES


def line_up(n_cars: int, labels: list[str] | None = None) -> list[dict]:
    """One JSON-ready entry per car. Without labels, cars are called by team and number."""
    entries = []
    for c in range(n_cars):
        teams = badges(n_cars)
        livery, second = teams[c % len(teams)], c // len(teams) % 2
        number = livery.numbers[second]
        entries.append({"name": labels[c] if labels else f"{livery.code} {number}", "team": livery.team, "code": livery.code,
                        "number": number, "second": bool(second), "body": list(livery.body), "accent": list(livery.accent),
                        "text": list(livery.text), "pattern": PATTERNS.index(livery.pattern)})
    return entries
