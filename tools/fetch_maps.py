"""Download the surroundings of each circuit from OpenStreetMap, and the f1-circuits outlines that build_tracks.py uses.

    .venv/Scripts/python.exe tools/fetch_maps.py [--only NAME ...]

Writes data/local/osm/<circuit>.json (Overpass answers: race roads with width and surface, pit lanes, gravel, barriers)
and data/local/f1-circuits.geojson. What is there already is not fetched again.
(c) OpenStreetMap contributors, ODbL 1.0 (openstreetmap.org/copyright): whatever is derived from it must name them, and a
published database derived from it must carry the same licence. f1-circuits: MIT, (c) Tomislav Bacinger.
"""
import argparse
import hashlib
import json
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from build_tracks import DATA, GEOJSON, GEOJSON_SHA256

LOCAL = DATA / "local"
OVERPASS = "https://overpass-api.de/api/interpreter"
AROUND_M = 250.0
PAUSE_S = 8.0
OUTLINES = {"Monza": "it-1922", "Silverstone": "gb-1948", "Spa": "be-1925", "Suzuka": "jp-1962", "Melbourne": "au-1953",
            "Catalunya": "es-1991", "Budapest": "hu-1986", "Spielberg": "at-1969", "Sakhir": "bh-2002", "YasMarina": "ae-2009",
            "Montreal": "ca-1978", "Austin": "us-2012", "Monaco": "mc-1929", "Singapore": "sg-2008", "Jeddah": "sa-2021",
            "Baku": "az-2016", "Shanghai": "cn-2004", "MexicoCity": "mx-1962", "SaoPaulo": "br-1940", "Imola": "it-1953",
            "Lusail": "qa-2004", "Miami": "us-2022", "LasVegas": "us-2023", "Zandvoort": "nl-1948"}
STREETS = {"Monaco", "Singapore", "Baku", "Melbourne", "Jeddah", "Montreal", "Miami", "LasVegas"}  # partly on roads for everybody
WANTED = ('way["highway"="raceway"]', 'way["leisure"="track"]["sport"="motor"]', 'way["natural"="sand"]',
          'way["surface"~"gravel|sand"]["area"="yes"]', 'way["area:highway"]', 'way["barrier"~"guard_rail|wall|jersey_barrier|kerb"]',
          'way["building"="grandstand"]')


def fetch(request, attempts: int = 5) -> bytes:
    for attempt in range(attempts):
        time.sleep(PAUSE_S * 2**attempt)
        try:
            with urlopen(request, timeout=180) as reply:
                return reply.read()
        except HTTPError as error:
            if error.code not in (429, 502, 503, 504):  # busy
                raise
    raise RuntimeError("the map server stays busy; try again later")


def query(outline: np.ndarray, streets: bool) -> str:
    lat = outline[:, 1]
    up = AROUND_M / 111_000
    right = up / np.cos(np.radians(lat.mean()))
    box = f"({lat.min() - up:.5f},{outline[:, 0].min() - right:.5f},{lat.max() + up:.5f},{outline[:, 0].max() + right:.5f})"
    roads = ('way["highway"~"^(motorway|trunk|primary|secondary|tertiary|residential|unclassified|service)$"]',) if streets else ()
    return "[out:json][timeout:120];(" + "".join(what + box + ";" for what in WANTED + roads) + ");out tags geom;"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=OUTLINES, default=list(OUTLINES))
    names = parser.parse_args().only
    folder = LOCAL / "osm"
    folder.mkdir(parents=True, exist_ok=True)
    shapes = LOCAL / "f1-circuits.geojson"
    if not shapes.exists():
        raw = fetch(GEOJSON)
        if hashlib.sha256(raw).hexdigest() != GEOJSON_SHA256:
            raise ValueError("the GeoJSON is not the version that was checked")
        shapes.write_bytes(raw)
    outlines = {f["properties"]["id"]: np.array(f["geometry"]["coordinates"])[:, :2]
                for f in json.loads(shapes.read_bytes())["features"]}
    for name in names:
        if (out := folder / f"{name}.json").exists():
            continue
        body = urlencode({"data": query(outlines[OUTLINES[name]], name in STREETS)}).encode()
        raw = fetch(Request(OVERPASS, body, headers={"User-Agent": "race-track-builder/1.0", "Accept": "application/json"}))
        found = json.loads(raw)
        if "remark" in found:
            raise RuntimeError(f"{name}: {found['remark']}")
        out.write_bytes(raw)
        ways = [w.get("tags", {}) for w in found["elements"]]
        race = [w for w in ways if w.get("highway") == "raceway"]
        print(f"{name:12} {len(raw) / 1e6:5.2f} MB  {len(race)} race roads, {sum('width' in w for w in race)} with width, "
              f"{sum(w.get('natural') == 'sand' or 'area' in w for w in ways)} areas, {sum('barrier' in w for w in ways)} barriers", flush=True)


if __name__ == "__main__":
    main()
