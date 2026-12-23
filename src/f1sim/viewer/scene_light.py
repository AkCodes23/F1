"""Puts the light of look.py onto the scene, with the map of where floodlights reach."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from panda3d.core import LVecBase4f, SamplerState, Texture
from ursina import scene

from . import quality
from .floodlights import pools
from .look import Look, linear, look_of, overcast

FLOOD_REACH_M = 34.0      # beyond the road's edge the light falls off over about this distance [E]
MAP_POINTS, MAP_ROOM_M = 1024, 120.0
UNEVEN = 0.38             # how much darker it is between two masts [E]
NOBODY = np.zeros((0, 2))
SIGHT_M = 9000.0          # in clear weather
_told: tuple[Look, float] | None = None


def shine(track, road_name: str, lamps: np.ndarray = NOBODY) -> Look:
    """The light of this circuit on everything in the scene, until the next circuit is drawn. `lamps`: (N, 2) where they hang."""
    look = look_of(road_name)
    picture, place = _flood_map(track, lamps) if look.floodlit else (_plain("everywhere lit"), (0.0, 0.0, 1.0, 1.0))
    rows = {f"{name}_{axis}": LVecBase4f(*row, 0) for name in ("shadow", "far") for axis, row in zip("xyz", np.eye(3))}
    scene.setShaderInputs(flood_map=picture, flood_place=LVecBase4f(*place), car_shadows=_no_shadows(), far_shadows=_no_shadows(),
                          shadow_at=(0.0, 0.0, 0.0), far_at=(0.0, 0.0, 0.0), detail=LVecBase4f(float(quality.current().materials), 0, 0, 0), **rows)
    send(look)
    return look


def send(look: Look, cover: float = 0.0, share: float = 1.0, haze=None, sight: float = SIGHT_M) -> None:
    """`cover`: 0 a clear sky .. 1 all cloud. `share`: of the light that is left. `haze`: its colour, sRGB, by default that of
    the clear sky. `sight`: metres after which it hides everything."""
    global _told
    now, haze = overcast(look, cover), look.horizon if haze is None else haze
    zenith = linear(now.zenith) * (1 - 0.5 * cover) + (0.02 if now.night else 0.25) * cover
    scene.setShaderInputs(sun_way=now.sun_way, sun_rgb=now.sun, sky_rgb=now.sky, bounce_rgb=now.bounce, zenith_rgb=tuple(map(float, zenith)),
                          horizon_rgb=tuple(map(float, linear(haze))), flood=LVecBase4f(now.floodlit, now.exposure * share, 0.0, 0.0),
                          fog_color=LVecBase4f(*map(float, haze), 1.0), fog_start=0.0, fog_end=float(sight))
    _told = look, cover


def shining() -> Look:
    """The light of the circuit that was drawn last."""
    return _told[0]


def cover() -> float:
    """How much cloud the light was last set for."""
    return _told[1]


@lru_cache(maxsize=1)
def _no_shadows() -> Texture:
    """What stands in for the map of shadows where there are no cars."""
    made = Texture("no shadows")
    made.setup2dTexture(1, 1, Texture.TFloat, Texture.FDepthComponent)
    made.setRamImage(np.ones(1, "<f4").tobytes())
    made.setMinfilter(SamplerState.FT_shadow)
    made.setMagfilter(SamplerState.FT_shadow)
    return made


@lru_cache(maxsize=1)
def _plain(name: str) -> Texture:
    made = Texture(name)
    made.setup2dTexture(1, 1, Texture.TUnsignedByte, Texture.FLuminance)
    made.setRamImage(b"\xff")
    return made


def flood_reach(track, points: np.ndarray, lamps: np.ndarray = NOBODY) -> np.ndarray:
    """0..1, how much of the floodlight of the road reaches these places (N, 2)."""
    from scipy.spatial import cKDTree
    away, i = cKDTree(track.centre).query(points)
    beyond = np.maximum(away - np.maximum(track.w_left, track.w_right)[i], 0.0)
    return np.exp(-(beyond / FLOOD_REACH_M) ** 1.35) * (1 - UNEVEN + UNEVEN * pools(lamps, points))


def _flood_map(track, lamps) -> tuple[Texture, tuple[float, float, float, float]]:
    low, high = track.centre.min(axis=0) - MAP_ROOM_M, track.centre.max(axis=0) + MAP_ROOM_M
    x, y = np.meshgrid(*[a + (np.arange(MAP_POINTS) + 0.5) / MAP_POINTS * (b - a) for a, b in zip(low, high)])
    reach = flood_reach(track, np.column_stack([x.ravel(), y.ravel()]), lamps).reshape(MAP_POINTS, MAP_POINTS)
    made = Texture("floodlight")
    made.setup2dTexture(MAP_POINTS, MAP_POINTS, Texture.TUnsignedByte, Texture.FLuminance)
    made.setRamImage((reach * 255).astype(np.uint8).tobytes())
    made.setWrapU(SamplerState.WM_clamp)
    made.setWrapV(SamplerState.WM_clamp)
    made.setMinfilter(SamplerState.FT_linear)
    made.setMagfilter(SamplerState.FT_linear)
    return made, (float(low[0]), float(low[1]), float(1 / (high[0] - low[0])), float(1 / (high[1] - low[1])))
