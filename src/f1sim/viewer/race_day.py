"""When each circuit's race was held in 2025, and where the sun stood then. No graphics library here.

[R] dates and start times: the 2025 Formula 1 calendar. Places: the circuits' coordinates to a tenth of a degree.
[P] the sun's place from them, with the usual formulas for its declination and the equation of time, good to about half a
degree. The Las Vegas date is that of the 2025 race too.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import NamedTuple

import numpy as np

INTO_RACE = timedelta(minutes=30)   # the light is that of this moment of the race
FLOODLIT_BELOW_DEG = 6.0            # floodlights are on while the sun is lower than this [E]


class RaceDay(NamedTuple):
    latitude: float      # degrees north
    longitude: float     # degrees east
    start: datetime      # UTC


def _day(latitude, longitude, month, day, hour, year=2025) -> RaceDay:
    return RaceDay(latitude, longitude, datetime(year, month, day, hour, tzinfo=timezone.utc))


RACES: dict[str, RaceDay] = {
    "Melbourne": _day(-37.8, 145.0, 3, 16, 4), "Shanghai": _day(31.3, 121.2, 3, 23, 7), "Suzuka": _day(34.8, 136.5, 4, 6, 5),
    "Sakhir": _day(26.0, 50.5, 4, 13, 15), "Jeddah": _day(21.6, 39.1, 4, 20, 17), "Miami": _day(26.0, -80.2, 5, 4, 20),
    "Imola": _day(44.3, 11.7, 5, 18, 13), "Monaco": _day(43.7, 7.4, 5, 25, 13), "Catalunya": _day(41.6, 2.3, 6, 1, 13),
    "Montreal": _day(45.5, -73.5, 6, 15, 18), "Spielberg": _day(47.2, 14.8, 6, 29, 13), "Silverstone": _day(52.1, -1.0, 7, 6, 14),
    "Spa": _day(50.4, 6.0, 7, 27, 13), "Budapest": _day(47.6, 19.2, 8, 3, 13), "Zandvoort": _day(52.4, 4.5, 8, 31, 13),
    "Monza": _day(45.6, 9.3, 9, 7, 13), "Baku": _day(40.4, 49.9, 9, 21, 11), "Singapore": _day(1.3, 103.9, 10, 5, 12),
    "Austin": _day(30.1, -97.6, 10, 19, 19), "MexicoCity": _day(19.4, -99.1, 10, 26, 20), "SaoPaulo": _day(-23.7, -46.7, 11, 9, 17),
    "LasVegas": _day(36.1, -115.2, 11, 23, 4), "Lusail": _day(25.5, 51.5, 11, 30, 16), "YasMarina": _day(24.5, 54.6, 12, 7, 13),
}


def sun_at(day: RaceDay, moment: datetime | None = None) -> tuple[float, float]:
    """(degrees above the horizon, degrees clockwise from north) of the sun."""
    moment = moment or day.start + INTO_RACE
    turn = 2 * np.pi * (moment.timetuple().tm_yday - 1 + (moment.hour - 12) / 24) / 365
    minutes = 229.18 * (0.000075 + 0.001868 * np.cos(turn) - 0.032077 * np.sin(turn) - 0.014615 * np.cos(2 * turn) - 0.040849 * np.sin(2 * turn))
    lean = (0.006918 - 0.399912 * np.cos(turn) + 0.070257 * np.sin(turn) - 0.006758 * np.cos(2 * turn) + 0.000907 * np.sin(2 * turn)
            - 0.002697 * np.cos(3 * turn) + 0.00148 * np.sin(3 * turn))
    solar = moment.hour * 60 + moment.minute + minutes + 4 * day.longitude
    hour, north = np.radians(solar / 4 - 180), np.radians(day.latitude)
    high = np.arcsin(np.sin(north) * np.sin(lean) + np.cos(north) * np.cos(lean) * np.cos(hour))
    way = np.arctan2(np.sin(hour), np.cos(hour) * np.sin(north) - np.tan(lean) * np.cos(north)) + np.pi
    return float(np.degrees(high)), float(np.degrees(way) % 360)
