"""Pit lane: the drive through it and the time at the box, against the stops of real races.

The drive is one car of the rules that is called in, on the real pit lane of the circuit (data/pit_lanes), from limit line to limit line
less its standing time. The standing time is what race/slow_stops.py gives to a whole field.
"""
from __future__ import annotations

import numpy as np

from f1sim.race.real_pitlanes import measured

from .figures import figure, missing

# Median over a real race of (time between the limit lines - standing time), s [M]. From OpenF1 race books, 2025 races (Las Vegas 2024).
REAL_LANE_LESS_STOP_S = {"Monza": 22.07, "Silverstone": 26.25, "Spa": 21.0, "Suzuka": 20.93, "Budapest": 19.06,
                         "Spielberg": 19.05, "YasMarina": 19.26, "Montreal": 21.08, "Austin": 21.51, "Monaco": 21.72,
                         "Singapore": 21.41, "Jeddah": 17.99, "Shanghai": 20.04, "MexicoCity": 19.87, "SaoPaulo": 20.87, "Imola": 27.61,
                         "Lusail": 25.79, "Miami": 19.82, "LasVegas": 18.73, "Zandvoort": 15.0,
                         "Baku": 17.84}  # no stop recorded: published visit of 2025 less 1.97 s, the median difference elsewhere
LANE_LIMIT_S = 1.6       # [E] as in tests/test_real_pitlanes.py
LANE_RESOLUTION_S = 0.5  # [E] The limit lines are known to a few metres, and OpenF1 does not say how it times the lane
# 567 stops of 23 races of 2024 and 2025 with a standing time, those of 7 s and more left out [M], see race/slow_stops.py
REAL_STAND = {"median": 2.6, "mean": 2.8, "slowest tenth starts at": 3.7}
STAND_LIMIT_S, STAND_RESOLUTION_S = 0.2, 0.1  # [E]; the real figures are rounded to 0.1 s [M]
SOURCE_LANE = "OpenF1, stops of the 2025 race (Baku: published visit) [M]; lane: OpenStreetMap contributors, ODbL"
SOURCE_STAND = "OpenF1 `stop_duration`, 567 stops of 23 races [M]"
NO_LANE = "data/pit_lanes is not here, so the limit lines are only estimates; build it with tools/build_pit_lanes.py"


def visit(name: str, car="f1-2025"):
    """One car drives in, stops and leaves again. (race, its record (t, d, speed, distance, inside), whether it left the road afterwards)"""
    from f1sim.car.condition_params import HARD
    from f1sim.race.drivers import RaceDrivers
    from f1sim.race.race import Race
    from f1sim.race.strategy import Decision

    race = Race(name, cars=1, laps=3, car=car, wearing=True, pits=True, fuel=20)
    race.pits._strategist = lambda now, model: Decision(HARD if not now.used else None, 0.0, "told to")
    lap, lane = race.sim.tracks[0].length, race.pits.lane
    start = (lane.entry_s - 600) % lap
    ideal = race.pits._ideal[np.searchsorted(race.pits._at, start) % len(race.pits._ideal)]
    race.place(0, distance=start, speed=0.6 * float(ideal))
    drivers, rows, went_off = RaceDrivers(race), [], False
    while (not race.pits.stops[0] or race.pits.inside[0] or race.t - rows[-1][0] > 1) and race.t < 120:
        race.step(drivers.act())
        rows.append((race.t, race.pits._d[0], race.sim.v[0], race.distance[0], race.pits.inside[0]))
    for _ in range(80):
        race.step(drivers.act())
        went_off |= bool(race.sim.off[0])
    return race, np.array(rows, dtype=float), went_off


def between_lines(race, rows: np.ndarray) -> tuple[float, float]:
    """(s between the limit lines, s of it standing)"""
    lane, inside = race.pits.lane, rows[:, 4] > 0
    t, d, v = rows[inside, 0], rows[inside, 1], rows[inside, 2]
    times = np.interp([lane.limit_start, lane.limit_end], d, t)
    return float(np.diff(times)[0]), float(np.count_nonzero(np.abs(v) < 0.05) * race.sim.dt)


def lane_figure(circuit: str) -> dict:
    from f1sim.car.race_car import race_car

    from .lap import CAR
    what = "drive through the pit lane"
    if circuit not in REAL_LANE_LESS_STOP_S:
        return missing("pit lane", what, circuit, "s", "no real lane time was measured for this circuit", SOURCE_LANE)
    race, rows, _ = visit(circuit, race_car(CAR, circuit))
    if not (race.pits.lane.real and measured(circuit)):
        return missing("pit lane", what, circuit, "s", NO_LANE, SOURCE_LANE)
    if not race.pits.stops[0]:
        return missing("pit lane", what, circuit, "s", "our car did not make its stop within 120 s", SOURCE_LANE)
    whole, standing = between_lines(race, rows)
    return figure("pit lane", what, circuit, "s", [(REAL_LANE_LESS_STOP_S[circuit], whole - standing)], limit=LANE_LIMIT_S,
                  resolution=LANE_RESOLUTION_S, source=SOURCE_LANE, relative=False, note="limit line to limit line, less the standing time")


def standing_figures() -> list[dict]:
    from f1sim.race.slow_stops import standing_time
    times = standing_time((np.arange(10000) + 0.5) / 10000)
    ours = {"median": np.median(times), "mean": np.mean(times), "slowest tenth starts at": np.quantile(times, 0.9)}
    return [figure("pit lane", f"standing time, {name}", "all circuits", "s", [(real, ours[name])], limit=STAND_LIMIT_S,
                   resolution=STAND_RESOLUTION_S, source=SOURCE_STAND, relative=False, note="our table was made from these very stops")
            for name, real in REAL_STAND.items()]
