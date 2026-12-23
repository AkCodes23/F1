"""The look of every viewer window: colours, typefaces and sizes, in one place. No graphics library here.

Lengths on screen are in dp: the window is always 1080 dp high, whatever its size in pixels.
"""
from __future__ import annotations

from pathlib import Path

SCREEN_H = 1080.0
EDGE = 32.0              # between the window's border and anything on it
PAD = 16.0               # inside a panel
RADIUS = 7.0

# Colours are (red, green, blue, opacity), 0..1
INK = (0.035, 0.045, 0.065, 0.80)     # behind text
INK_SOLID = (0.035, 0.045, 0.065, 0.975)
DARK_TEXT = (0.05, 0.06, 0.08, 1.0)   # on a light or bright ground
PAPER = (0.97, 0.97, 0.95, 1.0)       # text, and the ground of whatever is selected
MUTED = (0.70, 0.74, 0.80, 1.0)       # captions
FAINT = (1.0, 1.0, 1.0, 0.14)         # separators and empty bars
HOVER = (1.0, 1.0, 1.0, 0.16)
CLEAR = (1.0, 1.0, 1.0, 0.0)
GREEN = (0.20, 0.84, 0.46, 1.0)
RED = (0.98, 0.27, 0.25, 1.0)
BLUE = (0.34, 0.68, 1.0, 1.0)
AMBER = (1.0, 0.76, 0.18, 1.0)
PURPLE = (0.78, 0.52, 1.0, 1.0)      # the fastest lap of all
CHART = {"white": PAPER, "green": GREEN, "red": RED, "blue": BLUE, "amber": AMBER}
TYRES = {"soft": ("S", RED), "medium": ("M", (1.0, 0.84, 0.12, 1.0)), "hard": ("H", PAPER),
         "intermediate": ("I", GREEN), "wet": ("W", BLUE)}

# Read from Windows when the program runs and never copied, since their licence does not allow that. Elsewhere the
# typeface that comes with ursina (Open Sans, Apache licence) takes their place.
# Bahnschrift has no figures of equal width, so numbers that change are set in Segoe UI.
_WINDOWS_FONTS = Path("C:/Windows/Fonts")
_SEMIBOLD, _CONDENSED = 4 << 16, 13 << 16  # named styles inside the one Bahnschrift file
FACES = {"text": ("bahnschrift.ttf", 0), "bold": ("bahnschrift.ttf", _SEMIBOLD), "narrow": ("bahnschrift.ttf", _CONDENSED),
         "figures": ("seguisb.ttf", 0)}


def font_file(face: str) -> tuple[Path | None, int]:
    """(file, style inside it); None where Windows' typefaces are missing."""
    name, style = FACES[face]
    path = _WINDOWS_FONTS / name
    return (path, style) if path.exists() else (None, 0)


def mix(a, b, share: float) -> tuple:
    return tuple(x + (y - x) * share for x, y in zip(a, b))
