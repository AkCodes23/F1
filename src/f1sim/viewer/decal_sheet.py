"""One picture with the decals of every team of a field, so that cars and garages need one texture only. No graphics library.

One row for each team. Letters have the team's text colour on its body colour, and on its accent the darker or lighter
of two tones, whichever shows better.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from .emblems import LOGOS, emblem, lettering
from .liveries import INK, WHITE, Livery

WIDE, ROW = 1024, 128
CELLS = {  # (left, top, width, height) in a row, in pixels
    "emblem": (0, 0, 128, 128),
    "number 1": (128, 0, 96, 64), "number 2": (128, 64, 96, 64),              # on the body colour
    "fin number 1": (224, 0, 96, 64), "fin number 2": (224, 64, 96, 64),      # on the accent
    "name": (320, 0, 384, 128),                                               # on the accent
    "sign": (704, 0, 320, 128),                                               # for the garage, with its own ground
}
LINE, GAP = 10, 8        # of a sign, in pixels: the line in the accent, and the space round the emblem


def place(name: str, row: int, teams: int) -> tuple[float, float, float, float]:
    """(u0, v0, u1, v1) in the texture, v upwards."""
    left, top, wide, high = CELLS[name]
    tall = _height(teams)
    return left / WIDE, 1 - (row * ROW + top + high) / tall, (left + wide) / WIDE, 1 - (row * ROW + top) / tall


def draw(teams: tuple[Livery, ...], folder: Path = LOGOS) -> Image.Image:
    sheet = Image.new("RGBA", (WIDE, _height(len(teams))), (0, 0, 0, 0))
    for row, team in enumerate(teams):
        for name, picture in _row(team, folder).items():
            left, top, _, _ = CELLS[name]
            sheet.paste(picture, (left, row * ROW + top))
    return sheet


def readable_on(rgb) -> tuple[int, int, int]:
    """Dark or light letters, by the brightness of the ground."""
    return INK if 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] > 140 else WHITE


def _row(team: Livery, folder: Path) -> dict[str, Image.Image]:
    size = {name: cell[2:] for name, cell in CELLS.items()}
    on_accent = readable_on(team.accent)
    made = {"emblem": emblem(team.code, team.shape, team.text, size["emblem"][0], folder),
            "name": lettering(team.team.upper(), size["name"], on_accent), "sign": _sign(team, size["sign"], folder)}
    for k, number in enumerate(team.numbers, 1):
        made[f"number {k}"] = lettering(str(number), size[f"number {k}"], team.text)
        made[f"fin number {k}"] = lettering(str(number), size[f"fin number {k}"], on_accent)
    return made


def _sign(team: Livery, size: tuple[int, int], folder: Path) -> Image.Image:
    """Emblem and name on the body colour, over a line in the accent."""
    wide, high = size
    badge = high - LINE - 2 * GAP
    made = Image.new("RGBA", size, (*team.body, 255))
    made.paste((*team.accent, 255), (0, high - LINE, wide, high))
    made.alpha_composite(emblem(team.code, team.shape, team.text, badge, folder), (GAP, GAP))
    made.alpha_composite(lettering(team.team.upper(), (wide - badge - 3 * GAP, badge), team.text), (badge + 2 * GAP, GAP))
    return made


def _height(teams: int) -> int:
    """The next power of two, which graphics cards want."""
    return 1 << (teams * ROW - 1).bit_length()
