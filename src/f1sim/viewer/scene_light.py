"""Puts the light of look.py onto the scene, with the map of where floodlights reach."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from panda3d.core import LVecBase4f, SamplerState, Texture
from ursina import scene

from .look import Look, linear, look_of, overcast

FLOOD_REACH_M = 34.0      # beyond the road's edge the light falls off over about this distance [E]
MAP_POINTS, MAP_ROOM_M = 512, 220.0


def shine(track, road_name: str) -> Look:
    """The light of this circuit on everything in the scene, until the next circuit is drawn."""
    look = look_of(road_name)
    picture, place = _flood_map(track) if look.floodlit else (_plain("everywhere lit"), (0.0, 0.0, 1.0, 1.0))
    scene.setShaderInputs(flood_map=picture, flood_place=LVecBase4f(*place), car_shadows=_no_shadows(), shadow_x=LVecBase4f(1, 0, 0, 0),
                          shadow_y=LVecBase4f(0, 1, 0, 0), shadow_z=LVecBase4f(0, 0, 1, 0), shadow_at=(0.0, 0.0, 0.0),
                          fog_color=LVecBase4f(*look.horizon, 1.0), fog_start=0.0, fog_end=9000.0)
    send(look)
    return look


def send(look: Look, cover: float = 0.0) -> None:
    """`cover`: 0 a clear sky .. 1 all cloud."""
    now = overcast(look, cover)
    scene.setShaderInputs(sun_way=now.sun_way, sun_rgb=now.sun, sky_rgb=now.sky, bounce_rgb=now.bounce,
                          horizon_rgb=tuple(map(float, linear(now.horizon))), zenith_rgb=tuple(map(float, linear(now.zenith) * (1 - 0.5 * cover) + 0.25 * cover * (not now.night))),
                          flood=LVecBase4f(now.floodlit, now.exposure, 0.0, 0.0))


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


def flood_reach(track, points: np.ndarray) -> np.ndarray:
    """0..1, how much of the floodlight of the road reaches these places (N, 2)."""
    from scipy.spatial import cKDTree
    away, i = cKDTree(track.centre).query(points)
    beyond = np.maximum(away - np.maximum(track.w_left, track.w_right)[i], 0.0)
    return np.exp(-(beyond / FLOOD_REACH_M) ** 1.35)


def _flood_map(track) -> tuple[Texture, tuple[float, float, float, float]]:
    low, high = track.centre.min(axis=0) - MAP_ROOM_M, track.centre.max(axis=0) + MAP_ROOM_M
    x, y = np.meshgrid(*[a + (np.arange(MAP_POINTS) + 0.5) / MAP_POINTS * (b - a) for a, b in zip(low, high)])
    reach = flood_reach(track, np.column_stack([x.ravel(), y.ravel()])).reshape(MAP_POINTS, MAP_POINTS)
    made = Texture("floodlight")
    made.setup2dTexture(MAP_POINTS, MAP_POINTS, Texture.TUnsignedByte, Texture.FLuminance)
    made.setRamImage((reach * 255).astype(np.uint8).tobytes())
    made.setWrapU(SamplerState.WM_clamp)
    made.setWrapV(SamplerState.WM_clamp)
    made.setMinfilter(SamplerState.FT_linear)
    made.setMagfilter(SamplerState.FT_linear)
    return made, (float(low[0]), float(low[1]), float(1 / (high[0] - low[0])), float(1 / (high[1] - low[1])))
