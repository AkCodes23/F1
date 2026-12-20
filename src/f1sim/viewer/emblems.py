"""The sign of a team: its logo where this computer has one, else an emblem drawn here from its three letters.

Logos are data/local/logos/<CODE>.webp or .png. That folder belongs to the owner of the computer and is never published;
the program fetches nothing. SVG files must be turned into PNG first.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import style

LOGOS = Path(__file__).resolve().parents[3] / "data" / "local" / "logos"
KINDS = (".webp", ".png")
FILL = 0.92              # share of the picture that the emblem takes, so that its neighbours on a sheet stay apart
SEEN, GREY = 64, 24      # opacity from which a point counts; colours that differ less than this are of one tone
FINER = 4                # drawn this much larger and then made smaller, for smooth edges
OUTLINES = {             # corners in 0..1, y downwards; a disc has none
    "shield": ((0.10, 0.04), (0.90, 0.04), (0.90, 0.58), (0.50, 0.98), (0.10, 0.58)),
    "diamond": ((0.50, 0.0), (1.0, 0.5), (0.50, 1.0), (0.0, 0.5)),
    "hexagon": ((0.25, 0.07), (0.75, 0.07), (1.0, 0.5), (0.75, 0.93), (0.25, 0.93), (0.0, 0.5)),
}


def emblem(code: str, shape: str, rgb, size: int, folder: Path = LOGOS) -> Image.Image:
    """Square, on a transparent ground. A logo in white, grey or black is tinted with `rgb`, one with colours keeps them."""
    for kind in KINDS:
        path = folder / f"{code}{kind}"
        if not path.exists():
            continue
        try:
            with Image.open(path) as file:
                return _centred(_tinted(file.convert("RGBA"), rgb), size)
        except (OSError, ValueError) as error:
            warnings.warn(f"{path} cannot be read, an own emblem takes its place: {error}", stacklevel=2)
    return _centred(_drawn(code, shape, rgb, size * FINER), size)


def font(face: str, pixels: int) -> ImageFont.FreeTypeFont:
    """The typefaces of the window, read from Windows; the one inside the picture library elsewhere."""
    path, inside = style.font_file(face)
    return ImageFont.load_default(pixels) if path is None else ImageFont.truetype(str(path), pixels, index=inside)


def lettering(text: str, size: tuple[int, int], rgb, face: str = "bold") -> Image.Image:
    """One line, as large as fits into `size`, in its middle."""
    across, high = size[0] * FILL, size[1] * FILL
    left, top, right, bottom = font(face, 100).getbbox(text)
    pixels = max(6, int(100 * min(across / (right - left), high / (bottom - top))))
    made = Image.new("RGBA", size, (*rgb, 0))
    ImageDraw.Draw(made).text((size[0] / 2, size[1] / 2), text, (*rgb, 255), font(face, pixels), anchor="mm")
    return _placed(made.crop(made.getchannel("A").getbbox()), size, rgb)


def _tinted(picture: Image.Image, rgb) -> Image.Image:
    points = np.asarray(picture).astype(int)
    seen = points[points[..., 3] >= SEEN][:, :3]
    if not len(seen):
        raise ValueError("nothing to see in it")
    one_tone = len(seen) < points[..., 3].size and np.ptp(seen, axis=1).max() < GREY and np.ptp(seen, axis=0).max() < GREY
    if not one_tone:
        return picture
    made = Image.new("RGBA", picture.size, (*rgb, 0))
    made.putalpha(picture.getchannel("A"))
    return made


def _drawn(code: str, shape: str, rgb, size: int) -> Image.Image:
    """The shape in one colour, with the letters cut out of it."""
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    if shape in OUTLINES:
        draw.polygon([(x * (size - 1), y * (size - 1)) for x, y in OUTLINES[shape]], fill=255)
    else:
        draw.ellipse((0, 0, size - 1, size - 1), fill=255)
    draw.text((size / 2, size * 0.48), code, 0, font("bold", int(size * 0.36)), anchor="mm")
    made = Image.new("RGBA", (size, size), (*rgb, 0))
    made.putalpha(mask)
    return made


def _centred(picture: Image.Image, size: int) -> Image.Image:
    """Cut to what can be seen, then as large as fits."""
    picture = picture.crop(picture.getchannel("A").getbbox())
    share = size * FILL / max(picture.size)
    picture = picture.resize([max(1, round(side * share)) for side in picture.size], Image.Resampling.HAMMING)  # sharper ones overshoot and change the colour
    ground = np.asarray(picture)[..., :3].reshape(-1, 3).mean(axis=0)
    return _placed(picture, (size, size), [int(value) for value in ground])


def _placed(picture: Image.Image, size: tuple[int, int], rgb) -> Image.Image:
    made = Image.new("RGBA", size, (*rgb, 0))
    made.paste(picture, ((size[0] - picture.width) // 2, (size[1] - picture.height) // 2))
    return made
