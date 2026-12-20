"""The weather that belongs to a circuit, and a road that warms and cools with sun, cloud and rain (corrected car's races).

    weather = circuit_weather("Monza"); effects = [Sky(weather), ..., RoadHeat("Monza")]

In balance the road is warmer than the air by STORED, the heat left in it from the day, and by a share of the sun's height.
That share is set per circuit so that the mean road temperature of its race comes out as published (track/climate.py), which
hides the usual cloud of the place in it. After sunset nothing is added, and the stored heat fades by about 2 C in a race [M]. Clouds take sun away as Kasten and Czeplak (1980) found, 1 - 0.75 cloud^3.4 [R].
The road follows with a lag. So it cools by itself during a race: by 1.3 to 3.6 C where 0.5 to 7.8 were recorded in 15 races of OpenF1 [M]; the larger drops,
in Imola and Baku, must have had a cause that is not here, such as clouds that came.

Sky keeps the weather; RoadHeat only changes its road temperature. Left out: shadows, air that changes with the hour, wind
that cools the road, and stretches of road that differ. [R] published, [P] physics, [E] estimate.
"""
from __future__ import annotations

import math

from f1sim.track.climate import CAR_HEIGHT, CLIMATES, sun_height

from .effects import Effect
from .weather import DAMP_MM, Sky, Weather

STORED = 4.0                 # C above the air without sun, by day: night races of 2025 show 2.5 to 6.6 [R], here [E]
NIGHT_DROP = 2.0             # C that the road loses in a race after sunset: 0.5 to 2.1 in five of them [M]
WET_ABOVE = 2.0              # C above the air that a wet road keeps [E]
LAG_S, WET_LAG_S = 1500.0, 400.0  # s, in which the road follows when dry and when wet [E]
DUSK = 0.1                   # mean sine of the sun's height in a race below which it counts as one without sun
RACE_S = 5400.0              # s, the length of the races whose mean is published [E]
UPDATE_S, NOTICED = 5.0, 0.05  # s between looks, and C below which the tyres are not told


def circuit_weather(track: str, **changes) -> Weather:
    """The usual dry weather of the race there. `changes`: fields of Weather that should be otherwise."""
    c, (stored, gain) = CLIMATES[track], _warmth(track)
    start = c.air + stored + (gain * sun_height(c) if gain else NIGHT_DROP)
    usual = dict(air_temp=c.air, road_temp=start, wind=CAR_HEIGHT * c.wind,
                 wind_towards=c.wind_towards, gusts=CAR_HEIGHT * c.varies)
    return Weather(**(usual | changes))


def _warmth(track: str) -> tuple[float, float]:
    """C above the air that the road keeps without sun, and C that a sun straight above adds under the usual sky."""
    c = CLIMATES[track]
    mean = sum(sun_height(c, RACE_S * k / 10) for k in range(11)) / 11
    if mean < DUSK:
        return c.road - c.air - NIGHT_DROP / 2, 0.0
    return STORED, max(c.road - c.air - STORED, 0.0) / mean


class RoadHeat(Effect):
    """Give it after Sky. `track`: the circuit whose sun it is."""

    def __init__(self, track: str):
        self._climate, (self._stored, self._gain) = CLIMATES[track], _warmth(track)
        self.t = 0.0

    def bind(self, sim) -> None:
        self._sky = next((e for e in sim.effects if isinstance(e, Sky)), None)
        if self._sky is None:
            raise ValueError("RoadHeat needs a Sky")
        self.t, self._since, self.road = 0.0, 0.0, self._sky.weather.road_temp

    def balance(self) -> float:
        """C that the road would reach if sun and weather stayed as they are."""
        w = self._sky.weather
        if self._wet():
            return w.air_temp + WET_ABOVE
        return w.air_temp + self._stored + self._gain * sun_height(self._climate, self.t) * (1 - 0.75 * w.cloud ** 3.4)

    def _wet(self) -> bool:
        return self._sky.weather.rain > 0 or float(self._sky.water.mean()) > DAMP_MM

    def before(self, sim, cond, actions) -> None:
        self.t += sim.dt
        self._since += sim.dt
        if self._since < UPDATE_S - 1e-9:
            return
        goal = self.balance()
        self.road = goal + (self.road - goal) * math.exp(-self._since / (WET_LAG_S if self._wet() else LAG_S))
        self._since = 0.0
        if abs(self.road - self._sky.weather.road_temp) >= NOTICED:
            self._sky.change(road_temp=self.road)
