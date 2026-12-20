"""Weather that is picked while the cars drive, and comes on over minutes instead of at once.

    forecast = Forecast(sky); forecast.pick(now, sky="Rain", wind="Strong"); forecast.update(now) as time passes

Clouds come before the rain, and the rain stops before they go. Water on the road, rubber and tyres are not scripted:
they follow the rain by themselves (sim/weather.py), so a road takes many minutes to dry after the rain has stopped.

Rain classes follow the usual ones in meteorology: light below 2.5 mm/h, heavy above 7.6 mm/h [R: AMS Glossary of
Meteorology, "rain"]. The temperatures, the winds and how long a change takes are estimates [E].
"""
from __future__ import annotations

from typing import NamedTuple

from .weather import Sky, Weather

CHANGE_S = 240.0             # s from the choice until the weather is fully there [E]
UPDATE_S = 1.0               # s between steps of the change: too small to notice
FIRST, SECOND = (0.0, 0.6), (0.35, 1.0)  # shares of that time in which clouds and rain change, whichever goes first [E]


class SkyKind(NamedTuple):
    cloud: float             # 0 clear, 1 overcast
    rain: float              # mm/h
    air_temp: float          # C
    road_temp: float         # C


class WindKind(NamedTuple):
    wind: float              # m/s at the height of the car
    gusts: float             # m/s


SKIES = {"Sunny": SkyKind(0.0, 0.0, 25.0, 40.0), "Cloudy": SkyKind(0.9, 0.0, 22.0, 29.0),
         "Light rain": SkyKind(1.0, 1.5, 19.0, 23.0), "Rain": SkyKind(1.0, 4.0, 18.0, 21.0),
         "Heavy rain": SkyKind(1.0, 10.0, 17.0, 19.0)}
WINDS = {"Calm": WindKind(0.0, 0.0), "Breeze": WindKind(4.0, 1.0), "Strong": WindKind(9.0, 2.5)}


class _Change(NamedTuple):
    start: float                              # s
    values: dict[str, tuple[float, float]]    # field of Weather: (from, to)


class Forecast:
    """Moves the weather of a Sky towards what was picked last. Sky and wind are picked apart from each other.

    `home`: the weather of a circuit with a RoadHeat (sim/climate.py). Air temperatures then differ from it as they differ
    from "Sunny" here, and the road is left to the sun."""

    def __init__(self, sky: Sky, home: Weather | None = None):
        self.sky, self._home = sky, home
        self.picked: dict[str, str] = {}      # "sky" and "wind": name of the last choice
        self._running: dict[str, _Change] = {}
        self._due = 0.0

    def pick(self, now: float, sky: str | None = None, wind: str | None = None) -> None:
        """`now`: s of simulated time. The change starts from the weather of this moment."""
        for part, name, kinds in (("sky", sky, SKIES), ("wind", wind, WINDS)):
            if name is None:
                continue
            if name not in kinds:
                raise ValueError(f"no {part} {name!r}; there are {', '.join(kinds)}")
            values = {field: (getattr(self.sky.weather, field), to) for field, to in self._goal(kinds[name]).items()}
            self.picked[part], self._running[part] = name, _Change(now, values)
        self._due = now

    def _goal(self, kind: SkyKind | WindKind) -> dict[str, float]:
        goal = kind._asdict()
        if self._home is None or "road_temp" not in goal:
            return goal
        air = self._home.air_temp + goal["air_temp"] - SKIES["Sunny"].air_temp
        return {"cloud": goal["cloud"], "rain": goal["rain"], "air_temp": air}

    def update(self, now: float) -> None:
        """Call it in every step; it changes the weather once a second."""
        if not self._running or now < self._due:
            return
        self._due = now + UPDATE_S
        self.sky.change(**{k: v for change in self._running.values() for k, v in _at(change, now).items()})
        self._running = {part: change for part, change in self._running.items() if now < change.start + CHANGE_S}

    def left(self, now: float) -> float:
        """s until the weather is as picked."""
        return max((change.start + CHANGE_S - now for change in self._running.values()), default=0.0)


def _at(change: _Change, now: float) -> dict[str, float]:
    share = min(max((now - change.start) / CHANGE_S, 0.0), 1.0)
    before, after = change.values.get("rain", (0.0, 0.0))
    spans = {"cloud": FIRST, "rain": SECOND} if after > before else {"cloud": SECOND, "rain": FIRST}
    return {field: low + (high - low) * _eased(share, *spans.get(field, (0.0, 1.0)))
            for field, (low, high) in change.values.items()}


def _eased(share: float, start: float, end: float) -> float:
    """0 until `start`, 1 from `end` on, without a jolt at either."""
    x = min(max((share - start) / (end - start), 0.0), 1.0)
    return x * x * (3 - 2 * x)
