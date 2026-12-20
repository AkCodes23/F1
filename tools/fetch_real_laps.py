"""Download the fastest real qualifying lap of 2023-2025 on each circuit, to check the simulated car.

    .venv/Scripts/python.exe tools/fetch_real_laps.py [--only NAME ...]

Source: OpenF1 (openf1.org), which offers data from 2023 on free and without an account. The cars of
those three seasons were built to the same rules. Using the fastest of three qualifying sessions also
avoids wet ones. The data is kept for comparison on this computer and is not for redistribution.

Writes data/reference/<circuit>.csv (time, speed, rpm, gear, throttle, brake, drs, x, y, z; about
4 samples a second, metres) and data/reference/laps.json. A circuit that is there already is not fetched again:
delete its .csv to fetch it anew.
"""
import argparse
import csv
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "data" / "reference"
API = "https://api.openf1.org/v1/"
PAUSE_S = 2.2     # the free service allows 30 requests a minute
MARGIN = timedelta(seconds=2)
# our name: OpenF1's circuit_short_name
CIRCUITS = {"Monza": "Monza", "Silverstone": "Silverstone", "Spa": "Spa-Francorchamps", "Suzuka": "Suzuka",
            "Melbourne": "Melbourne", "Catalunya": "Catalunya", "Budapest": "Hungaroring", "Spielberg": "Spielberg",
            "Sakhir": "Sakhir", "YasMarina": "Yas Marina Circuit", "Montreal": "Montreal", "Austin": "Austin",
            "Monaco": "Monte Carlo", "Singapore": "Singapore", "Jeddah": "Jeddah", "Baku": "Baku",
            "Shanghai": "Shanghai", "MexicoCity": "Mexico City", "SaoPaulo": "Interlagos", "Imola": "Imola",
            "Lusail": "Lusail", "Miami": "Miami", "LasVegas": "Las Vegas", "Zandvoort": "Zandvoort"}


def get(query: str) -> list[dict]:
    for attempt in range(5):
        time.sleep(PAUSE_S * 2**attempt)
        try:
            with urlopen(Request(API + query, headers={"User-Agent": "python"}), timeout=60) as reply:
                return json.load(reply)
        except HTTPError as error:
            if error.code == 404:  # OpenF1's answer for "nothing found"
                return []
            if error.code != 429:
                raise
    raise RuntimeError(f"still rate limited: {query}")


def samples(endpoint: str, lap: dict, start: datetime, end: datetime) -> tuple[np.ndarray, list[dict]]:
    bounds = f"&date>{quote((start - MARGIN).isoformat())}&date<{quote((end + MARGIN).isoformat())}"
    rows = get(f"{endpoint}?session_key={lap['session_key']}&driver_number={lap['driver_number']}{bounds}")
    rows.sort(key=lambda r: r["date"])
    return np.array([(datetime.fromisoformat(r["date"]) - start).total_seconds() for r in rows]), rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=CIRCUITS, default=list(CIRCUITS))
    book = OUT / "laps.json"
    summary = json.loads(book.read_text()) if book.exists() else {}
    wanted = {n: CIRCUITS[n] for n in parser.parse_args().only if n not in summary or not (OUT / f"{n}.csv").exists()}
    if not wanted:
        print("every lap is there already")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = [s for year in (2023, 2024, 2025) for s in get(f"sessions?session_name=Qualifying&year={year}")]
    known = {s["circuit_short_name"] for s in sessions}
    for ours, theirs in wanted.items():
        if theirs not in known:
            print(f"{ours}: no session called {theirs!r}; names are {sorted(known)}")
            continue
        laps = []
        for session in (s for s in sessions if s["circuit_short_name"] == theirs):
            timed = [lap for lap in get(f"laps?session_key={session['session_key']}") if lap["lap_duration"] and lap["date_start"]]
            laps += [(lap["lap_duration"], session["year"], lap) for lap in timed]
        for seconds, year, lap in sorted(laps, key=lambda item: item[0])[:3]:
            start = datetime.fromisoformat(lap["date_start"])
            end = start + timedelta(seconds=seconds)
            t, car = samples("car_data", lap, start, end)
            tp, place = samples("location", lap, start, end)
            if len(t) > 100 and len(tp) > 100:
                break  # otherwise the telemetry is missing: use the next fastest lap
        else:
            print(f"{ours}: no telemetry for its fastest laps")
            continue
        xyz = [np.interp(t, tp, [p[axis] / 10 for p in place]) for axis in "xyz"]
        with open(OUT / f"{ours}.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["time", "speed", "rpm", "gear", "throttle", "brake", "drs", "x", "y", "z"])
            for i, row in enumerate(car):
                writer.writerow([round(t[i], 3), row["speed"], row["rpm"], row["n_gear"], row["throttle"], row["brake"],
                                 row["drs"], *(round(float(axis[i]), 2) for axis in xyz)])
        summary[ours] = {"lap_s": seconds, "year": year, "driver_number": lap["driver_number"],
                         "sectors_s": [lap[f"duration_sector_{k}"] for k in (1, 2, 3)], "speed_trap_kmh": lap["st_speed"]}
        print(f"{ours:12} {year} car {lap['driver_number']:>2} {seconds:8.3f} s  {len(t)} samples  "
              f"speed {min(r['speed'] for r in car)}-{max(r['speed'] for r in car)} km/h  max rpm {max(r['rpm'] for r in car)}  "
              f"drs {sorted({r['drs'] for r in car if r['drs'] is not None})}  height {min(xyz[2]):.0f}..{max(xyz[2]):.0f} m", flush=True)
        book.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
