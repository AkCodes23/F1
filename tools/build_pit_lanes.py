"""Build data/pit_lanes: where the pit lane of each circuit really runs, in the coordinates of data/tracks_v2.

    .venv/Scripts/python.exe tools/build_pit_lanes.py [--only NAME ...] [--map-only]

Needs data/local (tools/fetch_maps.py, tools/fetch_more_laps.py). Prints how far the sources lie apart.
Course: OpenStreetMap, the recorded cars where it has none. Limit lines: from the cars, see `limit_lines`.
`--map-only` never opens a recording and writes data/pit_lanes_osm, the lanes that may be published: OpenStreetMap and estimates.
See data/pit_lanes/SOURCE.md for licences and for what is measured and what is estimated.
"""
import argparse
import json

import numpy as np
from build_tracks import DATA, fit_line, similarity
from fetch_maps import LOCAL, OUTLINES
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.spatial import cKDTree

from f1sim.track.catalog_v2 import load_track_v2

OUT, PUBLIC = DATA / "pit_lanes", DATA / "pit_lanes_osm"
# OpenStreetMap ways of the lane, in driving order. Melbourne has none: its lane comes from the cars.
WAYS = {"Monza": (38168747,), "Silverstone": (227902927,), "Spa": (323851541,), "Suzuka": (120917578,), "Melbourne": (),
        "Catalunya": (33742214, 178416729, 178416733), "Budapest": (231417580,), "Spielberg": (289111668,),
        "Sakhir": (187123422,), "YasMarina": (176695254, 176695255, 176695253), "Montreal": (413000959,),
        "Austin": (514836373,), "Monaco": (850261588, 1388331347), "Singapore": (100484287,),
        "Jeddah": (1121870473, 1257884704, 1257884703), "Baku": (1513267145,),
        "Shanghai": (107371147, 107371138), "MexicoCity": (638504647, 772763791), "SaoPaulo": (33779109,),
        "Imola": (196368195,), "Miami": (1017340352,),
        "Lusail": (1037707300, 196193732), "LasVegas": (1223479152,),
        "Zandvoort": (38144527,)}
OSM, CARS, DRAWN = "osm", "openf1", "estimate"
LINE_AT_S = 30.0          # the recording starts this long before the moment the car crosses the line at the end of the lane
OUTSIDE_M = 9.0           # a car this far from the middle of the road is in the lane, for finding its run
ROAD_WITHIN_M = 7.0       # a mapped road this near is the circuit itself
ROAD_SMOOTH_M = 60.0      # over which the shift between the mapped circuit and ours is taken
SMOOTH_M = 5.0            # one standard deviation, takes the corners out of mapped polylines
JOIN_FROM_EDGE_M = 1.5    # the lane begins this far inside the road's edge
EXIT_FROM_EDGE_M = 3.0    # and ends this far inside it, so that a car has room for the next corner [E]
# Garages on the side of the lane towards the circuit. Beyond the lane there are 11 to 13 m to the swimming pool section,
# between lane and start straight 24 m: a garage building fits only there [E]
GARAGES_INSIDE = ("Monaco",)
BLEND_M = 45.0            # last part of either end, drawn so that it meets the road without an angle [E]
# At Lusail the map turns off at a radius of 42 m where cars do 260 km/h. A car would have to
# brake to 27 m/s for it, which is not plausible; no recording covers the entry [E]
ENTRY_BLEND_M = {"Lusail": 130.0}
FROM_EDGE_M = 5.5         # least distance of the limited lane from the road: half a lane, the wall and its stands [E]
PASSES = 40
# Length of the limited stretch where no stop was recorded [E]. Baku: the median visit of the 2025 race, 19.81 s (track/facts.py),
# less 4.89 s at 80 km/h. A visit is longer by that than the drive through at the limit, by 3.6 to 7.1 s on 14 other circuits.
LIMITED_M = {"Baku": 332.0}
USUAL_LIMITED_M = 380.0   # everywhere else without recordings: the straightest stretch of this length [E]
NOT_ALL_MAPPED = ("Melbourne", "Monaco")   # the map has no lane, or one with a hole of 80 m: nothing to publish


def dense(points: np.ndarray, step: float = 1.0) -> np.ndarray:
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    new = np.concatenate([[True], np.diff(d) > 1e-6])
    at = np.linspace(0, d[-1], max(2, int(round(d[-1] / step)) + 1))
    return np.column_stack([np.interp(at, d[new], points[new, k]) for k in (0, 1)])


class Place:
    """Where points lie beside the road: (unwrapped-at-the-line s, lateral, metres beyond the edge)."""

    def __init__(self, track):
        self.track, self._tree = track, cKDTree(track.centre)

    def __call__(self, points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = self.track
        i = self._tree.query(points)[1]
        away = points - t.centre[i]
        s = (t.s[i] + (away * t.tangent[i]).sum(1) + t.length / 2) % t.length - t.length / 2
        lateral = (away * t.normal[i]).sum(1)
        return s, lateral, np.where(lateral > 0, lateral - t.w_left[i], -lateral - t.w_right[i])

    def at(self, s, lateral) -> np.ndarray:
        return np.array([self.track.pose_at(float(a) % self.track.length, float(b))[:2]
                         for a, b in zip(s, np.broadcast_to(lateral, np.shape(s)))])


def recorded(name: str, place: Place) -> dict[str, dict]:
    """The cars that stopped, in the road's coordinates: t and xy, lane_s, t_car and speed."""
    track, laps = place.track, np.load(LOCAL / "openf1" / name / "qualifying.npz")
    number = next(k[:-6] for k in laps if k.endswith("_place"))
    raw = laps[f"{number}_place"]
    once = (raw[:, 0] >= 0) & (raw[:, 0] <= float(laps[f"{number}_lap_s"]))
    m, shift = fit_line(raw[once, 1:3], track.centre)
    for _ in range(PASSES):  # off the road as little as possible, as in build_tracks.lay_lap_on
        here = raw[once, 1:3] @ m.T + shift
        _, lateral, beyond = place(here)
        pull = -np.sign(lateral) * np.clip(beyond, 0, 1)
        if np.abs(pull).max() < 0.05:
            break
        m, shift = similarity(raw[once, 1:3], here + track.normal[place._tree.query(here)[1]] * pull[:, None])
    stops = np.load(LOCAL / "openf1" / name / "pits.npz")
    return {k[:-6]: {"t": stops[k][:, 0], "xy": stops[k][:, 1:3] @ m.T + shift, "lane_s": float(stops[f"{k[:-6]}_lane_s"]),
                     "t_car": stops[f"{k[:-6]}_car"][:, 0], "speed": stops[f"{k[:-6]}_car"][:, 1]}
            for k in stops if k.endswith("_place")}


def mapped(name: str, place: Place) -> tuple[list[np.ndarray], list[bool], np.ndarray]:
    """(ways of the lane, whether each is a tunnel, mean shift of the map beside the pits), shifted on to our road.

    The map is laid on the road as a whole with the f1-circuits outline. What is left beside the pits, up to 4 m, is
    taken out: the lane keeps its distance from the circuit as the map draws it.
    """
    outline = next(np.array(f["geometry"]["coordinates"])[:, :2] for f in
                   json.loads((LOCAL / "f1-circuits.geojson").read_bytes())["features"] if f["properties"]["id"] == OUTLINES[name])
    first = outline.mean(axis=0)
    lat, a, e2 = np.radians(first[1]), 6378137.0, 0.00669437999014
    w = 1 - e2 * np.sin(lat) ** 2
    metres = lambda p: np.radians(np.asarray(p) - first) * [a / np.sqrt(w) * np.cos(lat), a * (1 - e2) / w**1.5]
    loop, track = metres(outline)[:-1], place.track
    fits = [fit_line(points, track.centre) for points in (loop, loop[::-1])]
    fits = [f for f in fits if 0.9 < np.sqrt(np.linalg.det(f[0])) < 1.1]  # the wrong direction can shrink the map to a point
    m, shift = min(fits, key=lambda f: np.median(place._tree.query(dense(loop, 5.0) @ f[0].T + f[1])[0]))
    ways = {e["id"]: e for e in json.loads((LOCAL / "osm" / f"{name}.json").read_text(encoding="utf8"))["elements"] if "geometry" in e}
    xy = lambda e: dense(metres([[p["lon"], p["lat"]] for p in e["geometry"]]) @ m.T + shift)
    roads = [xy(e) for k, e in ways.items() if k not in WAYS[name] and e["tags"].get("highway") == "raceway"
             and "pit" not in e["tags"].get("name", "").lower()]
    off = road_shift(place, np.vstack(roads)) if roads else np.zeros(len(track.s))
    lane = []
    for k in WAYS[name]:
        points = xy(ways[k])
        i = place._tree.query(points)[1]
        lane.append(points - track.normal[i] * off[i, None])
    beside = np.abs((track.s + track.length / 2) % track.length - track.length / 2) < 300
    return lane, [ways[k]["tags"].get("tunnel") == "yes" for k in WAYS[name]], off[beside]


def road_shift(place: Place, roads: np.ndarray) -> np.ndarray:
    """Per station: how far to the left of our centreline the mapped circuit lies. 0 where no mapped road is near."""
    track = place.track
    distance, i = cKDTree(roads).query(track.centre)
    off = ((roads[i] - track.centre) * track.normal).sum(1)
    known = (distance < ROAD_WITHIN_M) & (np.abs(off) > 0.8 * distance)
    if known.mean() < 0.3:
        return np.zeros(len(off))
    filled = np.interp(track.s, track.s[known], off[known], period=track.length)
    step = track.length / len(off)
    return gaussian_filter1d(median_filter(filled, int(ROAD_SMOOTH_M / step) | 1, mode="wrap"), ROAD_SMOOTH_M / 2 / step, mode="wrap")


def driven(cars: dict[str, dict], place: Place) -> np.ndarray:
    """The line on which the recorded cars lie, from where they leave the road to where they are back."""
    runs = []
    for car in cars.values():
        out = np.abs(place(car["xy"])[1]) > OUTSIDE_M
        first = last = int(np.argmin(np.abs(car["t"] - LINE_AT_S + car["lane_s"] / 2)))
        while first > 0 and out[first - 1:first + 1].any():
            first -= 1
        while last < len(out) - 1 and out[last:last + 2].any():
            last += 1
        runs.append((first > 0, car["xy"][max(first - 12, 0):last + 12]))
    whole = [run for full, run in runs if full] or [run for _, run in runs]  # some recordings start in the lane
    guide, points = dense(max(whole, key=len)), np.vstack(whole)
    distance, at = cKDTree(guide).query(points)
    order = np.argsort(at[distance < 2.0], kind="stable")
    merged = points[distance < 2.0][order]
    at = at[distance < 2.0][order]
    marks = np.arange(0, at.max() - 2, 4)
    return np.array([np.median(merged[(at >= k) & (at < k + 4)], axis=0) for k in marks if ((at >= k) & (at < k + 4)).any()])


def course(name: str, place: Place, cars: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """(points every metre, source of each, tunnel or not, notes) before the ends are cut."""
    ways, tunnels, off = mapped(name, place)
    line = driven(cars, place) if cars else None
    notes = {"map_shift_m": round(float(np.median(off)), 2)}
    if not ways:
        points = dense(line)
        return points, np.full(len(points), CARS, dtype=object), np.zeros(len(points), bool), notes
    parts, sources, covered = [ways[0]], [OSM], [tunnels[0]]
    for way, tunnel in zip(ways[1:], tunnels[1:]):
        if np.hypot(*(way[0] - parts[-1][-1])) > 20:  # the map has a hole here
            here = cKDTree(line)
            a, b = here.query(parts[-1][-30])[1], here.query(way[min(25, len(way) - 1)])[1]
            parts[-1], way = parts[-1][:-30], way[min(25, len(way) - 1):]
            parts.append(line[a:b + 1]), sources.append(CARS), covered.append(False)
        parts.append(way), sources.append(OSM), covered.append(tunnel)
    marks = np.concatenate([np.full(len(p), k) for k, p in enumerate(parts)])
    raw = np.vstack(parts)
    points = dense(raw)
    k = marks[cKDTree(raw).query(points)[1]]
    if line is not None:
        line = line[place(line)[2] > 2.0]  # compare only where both are off the road
        apart = cKDTree(points).query(line)
        _, ours, _ = place(points[apart[1]])
        _, theirs, _ = place(line)
        notes |= {"cars_from_map_m": [round(float(v), 1) for v in np.percentile(apart[0], (50, 95))],
                  "cars_further_out_m": round(float(np.median(np.abs(theirs) - np.abs(ours))), 1)}
    return points, np.array(sources, dtype=object)[k], np.array(covered)[k], notes


def limit_lines(points: np.ndarray, cars: dict) -> dict:
    """Metres along `points` of the two lines between which the speed limit applies, and of the cars' stops.

    OpenF1 gives for each stop the moment the car crosses the second line and the time since the first. The
    recordings show it: at those two moments the cars are within a few metres of one another and at the limit.
    """
    tree, rows, stops, speeds = cKDTree(points), [], [], []
    for car in cars.values():
        at = lambda t: int(tree.query([np.interp(t, car["t"], car["xy"][:, k]) for k in (0, 1)])[1])
        rows.append((at(LINE_AT_S - car["lane_s"]), at(LINE_AT_S)))
        inside = (car["t_car"] > LINE_AT_S - car["lane_s"]) & (car["t_car"] < LINE_AT_S)
        speeds.append(np.percentile(car["speed"][inside], 80))
        if (car["speed"][inside] < 2).any():
            stops.append(at(car["t_car"][inside][car["speed"][inside] < 2].mean()))
    rows = np.array(rows, dtype=float)
    middle = np.median(rows, axis=0)
    spread = np.median(np.abs(rows - middle), axis=0)
    return {"lines": middle, "spread": spread, "stops": stops, "limit": float(round(np.median(speeds) / 10) * 10)}


def guessed_lines(name: str, place: Place, points: np.ndarray) -> np.ndarray:
    """The two limit lines where no stop was recorded [E]: along the straightest stretch of the part that is clear of the road."""
    clear = np.flatnonzero(place(points)[2] > 1.0)
    if name in LIMITED_M:
        return (clear[0] + clear[-1]) / 2 + np.array([-0.5, 0.5]) * LIMITED_M[name]
    along = np.gradient(gaussian_filter1d(points, SMOOTH_M, axis=0, mode="nearest"), axis=0)
    heading, size = np.unwrap(np.arctan2(along[:, 1], along[:, 0])), int(USUAL_LIMITED_M)
    starts = np.arange(clear[0], max(clear[-1] - size, clear[0]) + 1)
    first = min(starts, key=lambda k: np.ptp(heading[k:k + size + 1]))
    return np.array([first, min(first + size, len(points) - 1)], dtype=float)


def cut(place: Place, points, sources, tunnel, lines) -> tuple:
    """From where the lane is JOIN_FROM_EDGE_M inside the road's edge to where it is so again, the ends drawn in smoothly."""
    smooth = np.column_stack([gaussian_filter1d(points[:, k], SMOOTH_M, mode="nearest") for k in (0, 1)])
    beyond = place(smooth)[2]
    on_road = (beyond < -JOIN_FROM_EDGE_M) & ~tunnel
    first, last = int(lines[0]) + 25, int(lines[1]) - 25
    before, after = np.flatnonzero(on_road[:first]), last + np.flatnonzero(on_road[last:])
    start = before[-1] if len(before) else 0
    end = after[0] if len(after) else len(points) - 1
    return smooth, start, end


def ease(place: Place, points: np.ndarray, at_end: bool, inside: float = EXIT_FROM_EDGE_M, blend: float = BLEND_M) -> np.ndarray:
    """The last `blend` metres redrawn as a curve that meets the road at its own angle."""
    if not at_end:
        return ease(place, points[::-1], True, JOIN_FROM_EDGE_M, blend)[::-1]
    keep = len(points) - int(blend)
    track = place.track
    s, lateral, _ = place(points[-1:])
    forward = np.sign(np.dot(points[-1] - points[-10], track.tangent[place._tree.query(points[-1])[1]]))
    side, s1 = np.sign(lateral[0]), float(s[0] + forward * 12.0)
    right, left = track.widths_at(s1 % track.length)
    x, y, heading = track.pose_at(s1 % track.length, side * ((left if side > 0 else right) - inside))
    a, b = points[keep], np.array([x, y])
    go = points[keep] - points[keep - 3]
    size = np.hypot(*(b - a))
    ta, tb = go / np.hypot(*go) * size, forward * np.array([np.cos(heading), np.sin(heading)]) * size
    u = np.linspace(0, 1, 60)[1:, None]
    curve = a * (2 * u**3 - 3 * u**2 + 1) + ta * (u**3 - 2 * u**2 + u) + b * (3 * u**2 - 2 * u**3) + tb * (u**3 - u**2)
    return np.vstack([points[:keep + 1], curve])


def push_out(place: Place, points: np.ndarray, first: int, last: int) -> tuple[np.ndarray, float]:
    """Moves the limited part away from the road where the wall would not fit. Returns the largest move."""
    s, lateral, beyond = place(points)
    short = np.clip(FROM_EDGE_M - beyond, 0, None)
    row = np.arange(len(points))
    short[(row < first) | (row > last)] = 0
    if short.max() == 0:
        return points, 0.0
    move = gaussian_filter1d(maximum_filter1d(short, 41), 12.0)
    i = place._tree.query(points)[1]
    return points + place.track.normal[i] * (np.sign(lateral) * move)[:, None], float(short.max())


def build(name: str, map_only: bool = False) -> tuple[np.ndarray, dict]:
    track, _, _ = load_track_v2(name)
    place = Place(track)
    cars = {} if map_only else recorded(name, place)
    points, sources, tunnel, notes = course(name, place, cars)
    if cars:
        found = limit_lines(points, cars)
    else:
        found = {"lines": guessed_lines(name, place, points), "spread": None, "stops": [], "limit": 80.0}
    smooth, start, end = cut(place, points, sources, tunnel, found["lines"])
    lane = ease(place, ease(place, smooth[start:end + 1], True), False, blend=ENTRY_BLEND_M.get(name, BLEND_M))
    tree = cKDTree(lane)
    along = lambda i: int(tree.query(smooth[int(i)])[1])
    first, last = along(max(found["lines"][0], start)), along(min(found["lines"][1], end))
    lane, moved = push_out(place, lane, first + 25, last - 5)
    near, where = cKDTree(smooth).query(lane)
    source = np.where(near < 0.6, sources[where], DRAWN)
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(lane, axis=0).T))])
    middle = float(np.mean([min(found["stops"]), max(found["stops"])])) if found["stops"] else float(np.mean(found["lines"]))
    side = int(np.sign(np.median(place(lane[first:last])[1])))
    quarters = [[round(float(v), 3) for v in track.pose_at(track.length * k / 4, 0.0)[:2]] for k in range(4)]
    info = {"side": side, "garage_side": -side if name in GARAGES_INSIDE else side, "limit_kmh": found["limit"], "limit_start_m": round(float(d[first]), 1), "limit_end_m": round(float(d[last]), 1),
            "boxes_middle_m": round(float(d[along(middle)]), 1), "length_m": round(float(d[-1]), 1),
            "course_source": sorted(set(source)), "limit_source": CARS if cars else DRAWN, "boxes_source": CARS if found["stops"] else DRAWN,
            "limit_spread_m": None if found["spread"] is None else [round(float(v), 1) for v in found["spread"]],
            "moved_out_m": round(moved, 1), **notes,
            "road": {"length_m": round(track.length, 3), "quarters": quarters}}
    return np.column_stack([lane, source, tunnel[where].astype(int)]), info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=WAYS, default=list(WAYS))
    parser.add_argument("--map-only", action="store_true", help="without OpenF1, for data/pit_lanes_osm")
    asked = parser.parse_args()
    out = PUBLIC if asked.map_only else OUT
    out.mkdir(parents=True, exist_ok=True)
    book = out / "lanes.json"
    lanes = json.loads(book.read_text()) if book.exists() else {}
    for name in asked.only:
        if asked.map_only and name in NOT_ALL_MAPPED:
            continue
        rows, lanes[name] = build(name, asked.map_only)
        text = "\n".join(f"{x:.2f},{y:.2f},{source},{tunnel}" for x, y, source, tunnel in rows)
        (out / f"{name}.csv").write_text(f"# x_m,y_m,source,tunnel  (c) OpenStreetMap contributors, ODbL 1.0: see SOURCE.md\n{text}\n")
        print(name, {k: v for k, v in lanes[name].items() if k != "road"}, flush=True)
    book.write_text(json.dumps(dict(sorted(lanes.items())), indent=1) + "\n")


if __name__ == "__main__":
    main()
