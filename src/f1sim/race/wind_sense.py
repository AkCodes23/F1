"""What a driver knows about today's wind: where on the lap it will leave the car with less grip than in still air."""
from __future__ import annotations

import numpy as np

from f1sim.sim.airflow import downforce_kept
from f1sim.sim.weather import Weather

LOOK_AHEAD_M = 300.0  # about one braking zone and its corner: a driver slows for the worst of it [E]
SLOWEST = 15.0        # m/s; below it the downforce no longer matters


def grip_in_wind(sim, speed: np.ndarray, weather: Weather, params=None) -> np.ndarray:
    """Share of the cornering grip to count on at each station of the first circuit, 1 at most. `speed`: m/s planned
    there. The typical gust is taken to blow from behind, so that it surprises nobody."""
    track = sim.tracks[0]
    if not weather.wind and not weather.gusts:
        return np.ones(len(track.s))
    v = np.maximum(speed, SLOWEST)
    heading = np.arctan2(track.tangent[:, 1], track.tangent[:, 0])
    ahead = np.maximum(v - weather.wind * np.cos(weather.wind_towards - heading) - weather.gusts, 1.0)
    across = weather.wind * np.sin(weather.wind_towards - heading)
    front, rear = downforce_kept(ahead, across, params)
    lift = (ahead**2 + across**2) / v**2 * np.minimum(front, rear)
    down = 0.5 * weather.density * sim.car.lift_area * v**2
    share = np.minimum((lift * down + 9.81 * sim.car.mass) / (down + 9.81 * sim.car.mass), 1.0)
    steps = int(LOOK_AHEAD_M / (track.length / len(track.s))) + 1
    windows = np.lib.stride_tricks.sliding_window_view(np.append(share, share[:steps - 1]), steps)
    return windows.min(axis=1)
