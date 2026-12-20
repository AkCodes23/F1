"""Download more real laps from OpenF1: the road's width and shape, the pit lanes and the tyres are measured from them.

    .venv/Scripts/python.exe tools/fetch_more_laps.py [--only NAME ...]

Needs data/reference/laps.json (tools/fetch_real_laps.py). Writes to data/local/openf1/<circuit>/, which stays on this
computer: like data/reference it is not for redistribution. What is there already is not fetched again.
  qualifying.npz   the best lap of up to DRIVERS drivers, in the session of the fastest lap: arrays <number>_car
                   (t s, speed km/h, throttle %, brake %, gear, drs) and <number>_place (t s, x, y, z in metres)
  pits.npz         the same from PIT_BEFORE_S before to PIT_AFTER_S after a race stop, for PIT_CARS cars
  race.json        lap times, stints (compound, age) and pit stops of every car in that year's race
"""
import argparse
import json
from datetime import datetime, timedelta

import numpy as np
from fetch_real_laps import CIRCUITS, OUT, get, samples

LOCAL = OUT.parent / "local" / "openf1"
DRIVERS, PIT_CARS = 14, 4
WITHIN = 1.03                # of the fastest lap: slower ones were not pushing
PIT_BEFORE_S, PIT_AFTER_S = 30.0, 50.0
CAR = ("speed", "throttle", "brake", "n_gear", "drs")


def record(source: dict, start: datetime, seconds: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Car and place of one car, or None where the telemetry is missing."""
    end = start + timedelta(seconds=seconds)
    (t, car), (tp, place) = (samples(what, source, start, end) for what in ("car_data", "location"))
    if len(t) < 2 * seconds or len(tp) < 2 * seconds:
        return None
    return (np.column_stack([t, [[row[k] or 0 for k in CAR] for row in car]]),
            np.column_stack([tp, [[row[k] / 10 for k in "xyz"] for row in place]]))


def qualifying(session: dict) -> dict[str, np.ndarray]:
    best: dict[int, dict] = {}
    for lap in get(f"laps?session_key={session['session_key']}"):
        number, seconds = lap["driver_number"], lap["lap_duration"]
        if seconds and lap["date_start"] and seconds < best.get(number, {"lap_duration": np.inf})["lap_duration"]:
            best[number] = lap
    laps = sorted(best.values(), key=lambda lap: lap["lap_duration"])
    out = {}
    for lap in (lap for lap in laps[:DRIVERS] if lap["lap_duration"] <= WITHIN * laps[0]["lap_duration"]):
        found = record(lap, datetime.fromisoformat(lap["date_start"]), lap["lap_duration"])
        if found:
            number = lap["driver_number"]
            out |= {f"{number}_car": found[0], f"{number}_place": found[1], f"{number}_lap_s": np.array(lap["lap_duration"])}
    return out


def race(session: dict) -> tuple[dict, dict[str, np.ndarray]]:
    key = session["session_key"]
    books = {"session_key": key, "date_start": session["date_start"],
             "laps": [{k: lap.get(k) for k in ("driver_number", "lap_number", "lap_duration", "is_pit_out_lap", "date_start")}
                      for lap in get(f"laps?session_key={key}")],
             "stints": get(f"stints?session_key={key}"), "pits": get(f"pit?session_key={key}"),
             "weather": get(f"weather?session_key={key}")}
    stops, cars = {}, set()
    for stop in books["pits"]:
        length = stop.get("pit_duration") or stop.get("lane_duration")
        if len(cars) == PIT_CARS or stop["driver_number"] in cars or not length or length > 40 or stop["lap_number"] < 3:
            continue
        start = datetime.fromisoformat(stop["date"]) - timedelta(seconds=PIT_BEFORE_S)
        found = record(stop | {"session_key": key}, start, PIT_BEFORE_S + PIT_AFTER_S)
        if found:
            cars.add(number := stop["driver_number"])
            stops |= {f"{number}_car": found[0], f"{number}_place": found[1], f"{number}_lane_s": np.array(length)}
    return books, stops


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=CIRCUITS, default=list(CIRCUITS))
    years = {name: lap["year"] for name, lap in json.loads((OUT / "laps.json").read_text()).items()}
    names = parser.parse_args().only
    sessions = [s for year in sorted({years[n] for n in names}) for s in get(f"sessions?year={year}")]
    for name in names:
        folder = LOCAL / name
        folder.mkdir(parents=True, exist_ok=True)
        find = lambda kind: next((s for s in sessions if s["session_name"] == kind and s["year"] == years[name]
                                  and s["circuit_short_name"] == CIRCUITS[name]), None)
        if not (folder / "qualifying.npz").exists() and (session := find("Qualifying")):
            np.savez_compressed(folder / "qualifying.npz", **(laps := qualifying(session)))
            print(f"{name:12} {years[name]} qualifying: {len(laps) // 3} drivers", flush=True)
        if not (folder / "race.json").exists() and (session := find("Race")):
            books, stops = race(session)
            np.savez_compressed(folder / "pits.npz", **stops)
            (folder / "race.json").write_text(json.dumps(books))
            print(f"{name:12} {years[name]} race: {len(books['laps'])} laps, {len(books['stints'])} stints, "
                  f"{len(stops) // 3} stops followed", flush=True)


if __name__ == "__main__":
    main()
