"""The light of a circuit: sun, sky, haze and floodlights, from its theme and the hour of its race. No graphics library here.

Colours of light are linear; those of the theme are as seen on screen (sRGB). How strong each light is, is [E]: set by eye.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .race_day import FLOODLIT_BELOW_DEG, RACES, sun_at
from .themes import THEMES

NIGHT_BELOW_DEG = -4.0


@dataclass(frozen=True)
class Look:
    sun_way: tuple[float, float, float]     # unit vector towards the light that throws shadows (x, up, y)
    sun: tuple[float, float, float]         # its light
    sky: tuple[float, float, float]         # light from above, in the shade
    bounce: tuple[float, float, float]      # light from below
    horizon: tuple[float, float, float]     # colour of the haze and of the sky near the horizon, sRGB
    zenith: tuple[float, float, float]      # sRGB
    clouds: float
    floodlit: float = 0.0                   # 0 no floodlights, 1 they are the only light
    exposure: float = 1.0
    elevation: float = 45.0                 # of the real sun, degrees

    @property
    def night(self) -> bool:
        return self.floodlit > 0.5


def linear(rgb) -> np.ndarray:
    """From screen colours to light."""
    return np.asarray(rgb, float) ** 2.2


def towards(elevation: float, azimuth: float) -> tuple[float, float, float]:
    """Unit vector (x east, up, y north)."""
    e, a = np.radians(elevation), np.radians(azimuth)
    return float(np.cos(e) * np.sin(a)), float(np.sin(e)), float(np.cos(e) * np.cos(a))


def look_of(name: str) -> Look:
    theme = THEMES[name]
    elevation, azimuth = sun_at(RACES[name]) if name in RACES else (45.0, 220.0)
    if elevation < NIGHT_BELOW_DEG:
        return _night(theme, elevation)
    if elevation < FLOODLIT_BELOW_DEG:
        return _dusk(theme, elevation, azimuth)
    return _day(theme, elevation, azimuth)


def _day(theme, elevation: float, azimuth: float) -> Look:
    low = np.clip((38.0 - elevation) / 34.0, 0.0, 1.0)     # a lower sun is weaker and warmer
    sun = np.array([2.45, 2.30, 2.05]) * (1 - 0.30 * low) * np.array([1.0, 1 - 0.13 * low, 1 - 0.34 * low]) * (1 - 0.30 * max(theme.clouds - 0.5, 0) * 2)
    sky = 0.30 * linear(theme.zenith) / linear(theme.zenith).mean() * 0.62 + 0.38 * linear(theme.horizon)
    return Look(towards(max(elevation, 9.0), azimuth), _t(sun), _t(sky), _t(0.28 * linear(theme.grass) + 0.05),
                theme.horizon, theme.zenith, theme.clouds, elevation=elevation)


def _dusk(theme, elevation: float, azimuth: float) -> Look:
    return Look(towards(8.0, azimuth), (1.85, 1.38, 1.02), (0.44, 0.42, 0.50), (0.13, 0.11, 0.10),
                (0.93, 0.62, 0.43), (0.16, 0.22, 0.43), max(theme.clouds, 0.25), floodlit=0.45, exposure=1.15, elevation=elevation)


def _night(theme, elevation: float) -> Look:
    glow = np.clip(theme.buildings / 200, 0.15, 1.0)       # a city lights its own haze
    horizon = np.array([0.055, 0.060, 0.090]) * (1 - glow) + np.array([0.205, 0.150, 0.135]) * glow
    return Look(towards(62.0, 145.0), (2.75, 2.80, 2.82), (0.034, 0.038, 0.054), (0.036, 0.036, 0.040), _t(horizon), (0.012, 0.016, 0.040),
                0.35 * theme.clouds, floodlit=1.0, exposure=1.05, elevation=elevation)


def _t(values) -> tuple[float, float, float]:
    return tuple(float(v) for v in values)


def overcast(look: Look, cover: float) -> Look:
    """The same place under this share of cloud: less sun, its light spread over the sky."""
    keep = 1 - 0.94 * cover
    spread = np.array(look.sun) * 0.24 * cover * (0.0 if look.night else 1.0)
    return replace(look, sun=_t(np.array(look.sun) * (1.0 if look.night else keep)), sky=_t(np.array(look.sky) + spread))
