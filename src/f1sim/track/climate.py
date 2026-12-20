"""Typical dry-race weather of each circuit in the month of its 2025 race, and the height of the sun.

Air and road are means of races of 2024 and 2025 [R]: FIA race weather reports (fia.com, "..._timing_raceweatherreport_v01.pdf",
middle of the lowest and highest figure) and f1dailybrief.com/stats/weather/seasons/2025 (race means). Where 2025 was wet, only
2024 counts; Montreal and Miami are from the dry hours of races with showers, SaoPaulo and Silverstone rest on one race.
One or two races are a sample, not a climate: 2024 and 2025 differ by up to 20 C of road temperature (Suzuka, Baku, Spa).

Wind is measured [M] in the race of OpenF1 (data/local/openf1): mean vector, and what varies around it. The circuit's x axis
points east and y north to within 2.4 degrees [M]; that OpenF1 gives the direction it blows FROM is assumed [E], as is all of
Miami, LasVegas and Zandvoort (direction) and everything about the axes of Lusail.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

CAR_HEIGHT = 0.7             # wind at the car against that of the station, higher up [E]


@dataclass(frozen=True)
class Climate:
    air: float                   # C
    road: float                  # C, mean of a race
    wind: float                  # m/s at the weather station: length of the mean vector
    blows_from: float            # degrees, 0 north, 90 east
    varies: float                # m/s, spread around the mean, per axis
    start: str                   # UTC, about a quarter of an hour after the hour of the 2025 race
    latitude: float              # degrees north
    longitude: float             # degrees east

    @property
    def wind_towards(self) -> float:
        """rad in the circuit's axes, as in Weather."""
        return math.radians(270.0 - self.blows_from) % (2 * math.pi)


CLIMATES: dict[str, Climate] = {
    "Melbourne": Climate(21.7, 37.9, 2.4, 251, 1.5, "2025-03-16 04:03", -37.85, 144.97),
    "Shanghai": Climate(27.2, 34.8, 2.0, 250, 0.9, "2025-03-23 07:03", 31.34, 121.22),
    "Suzuka": Climate(17.9, 28.1, 0.8, 315, 0.7, "2025-04-06 05:03", 34.84, 136.53),
    "Sakhir": Climate(27.1, 31.6, 0.3, 47, 0.5, "2025-04-13 15:03", 26.03, 50.51),
    "Jeddah": Climate(27.6, 34.2, 0.2, 174, 0.7, "2025-04-20 17:03", 21.64, 39.10),
    "Miami": Climate(26.6, 38.3, 1.0, 110, 0.5, "2025-05-04 20:03", 25.96, -80.24),
    "Imola": Climate(24.0, 42.0, 2.6, 293, 1.4, "2025-05-18 13:03", 44.34, 11.71),
    "Monaco": Climate(22.4, 43.2, 0.1, 207, 0.7, "2025-05-25 13:03", 43.74, 7.43),
    "Catalunya": Climate(26.5, 44.7, 0.8, 222, 1.1, "2025-06-01 13:03", 41.57, 2.26),
    "Montreal": Climate(24.2, 49.5, 0.1, 348, 0.9, "2025-06-15 18:03", 45.50, -73.53),
    "Spielberg": Climate(30.5, 49.0, 1.8, 53, 0.7, "2025-06-29 13:03", 47.22, 14.76),
    "Silverstone": Climate(15.5, 26.9, 0.9, 55, 1.2, "2025-07-06 14:03", 52.07, -1.02),
    "Spa": Climate(21.0, 40.9, 1.2, 320, 0.8, "2025-07-27 13:03", 50.43, 5.97),
    "Budapest": Climate(22.0, 32.0, 1.8, 263, 0.8, "2025-08-03 13:03", 47.58, 19.25),
    "Zandvoort": Climate(20.2, 27.7, 1.5, 225, 1.0, "2025-08-31 13:03", 52.39, 4.55),
    "Monza": Climate(26.9, 43.0, 2.3, 191, 0.8, "2025-09-07 13:03", 45.62, 9.29),
    "Baku": Climate(23.5, 34.5, 0.2, 62, 0.8, "2025-09-21 11:03", 40.37, 49.84),
    "Singapore": Climate(29.1, 33.9, 1.0, 157, 0.6, "2025-10-05 12:03", 1.29, 103.86),
    "Austin": Climate(28.5, 46.1, 0.7, 288, 1.0, "2025-10-19 19:03", 30.14, -97.63),
    "MexicoCity": Climate(26.6, 50.1, 1.4, 254, 1.1, "2025-10-26 20:03", 19.40, -99.09),
    "SaoPaulo": Climate(17.4, 30.8, 1.3, 172, 0.7, "2025-11-09 17:03", -23.70, -46.70),
    "LasVegas": Climate(17.0, 19.5, 0.5, 0, 0.9, "2025-11-23 04:03", 36.12, -115.17),
    "Lusail": Climate(22.6, 28.0, 0.5, 355, 0.6, "2025-11-30 16:03", 25.49, 51.45),
    "YasMarina": Climate(26.6, 30.7, 1.2, 313, 0.9, "2025-12-07 13:03", 24.47, 54.61),
}


def sun_height(climate: Climate, seconds: float = 0.0) -> float:
    """Sine of the sun's height `seconds` after the start of the race, 0 when it is down. To about 1 degree [P]."""
    at = datetime.fromisoformat(climate.start)
    year = 2 * math.pi * (at.timetuple().tm_yday - 81) / 365
    tilt = math.radians(23.44) * math.sin(year)
    early = 9.87 * math.sin(2 * year) - 7.53 * math.cos(year) - 1.5 * math.sin(year)  # minutes, equation of time
    hour = at.hour + (at.minute + early) / 60 + seconds / 3600 + climate.longitude / 15
    place = math.radians(climate.latitude)
    return max(math.sin(place) * math.sin(tilt) + math.cos(place) * math.cos(tilt) * math.cos(math.radians(15 * (hour - 12))), 0.0)
