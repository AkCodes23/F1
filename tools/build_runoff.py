"""Build data/runoff: what lies beside the road of each circuit, and how far away the barrier is.

    .venv/Scripts/python.exe tools/build_runoff.py [--only NAME ...]

Needs data/local (tools/fetch_maps.py). Every STEP_M along the road a ray goes out on either side, across the mapped
gravel, race-road areas and barriers. Published barriers (data/runoff/walls.json) win over the map; what both lack is an
estimate [E], see `BESIDE` and data/runoff/SOURCE.md. Run it again after a change of the roads in data/tracks_v2.
Prints how much is mapped, and how the width of the road compares with mapped areas.
"""
import argparse
import json

import numpy as np
from build_tracks import DATA, fit_line
from fetch_maps import LOCAL, OUTLINES
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.spatial import cKDTree

from f1sim.track.catalog_v2 import CIRCUITS, WAITING, load_track_v2
from f1sim.track.runoff import LEAST_BARRIER_M, MOST_BANDS, STEP_M, VERGE_M, road_key

OUT = DATA / "runoff"
REACH_M = 60.0            # a barrier further from the edge is not the one a car meets
STAND_M = 3.0             # the barrier stands at least this far in front of a mapped grandstand [E]
SAME_SIZE = 0.02          # share by which the map's scale may differ from the road's; 0.003 at most is seen
THIN_M = 1.0              # strips narrower than this are left out
GAP_M = 40.0              # holes in a mapped barrier shorter than this are bridged
BEND = 1 / 300            # 1/m: sharper is a corner with a run-off outside
BEFORE_M, AFTER_M = 40.0, 80.0   # the run-off begins this far before the bend and ends this far behind it [E]
ROAD_WITHIN_M, ROAD_SMOOTH_M = 7.0, 60.0  # as in build_pit_lanes.road_shift
ENOUGH = 0.30             # share of a class that must be mapped before its median stands for the rest
TEMPORARY = ("Monaco", "Singapore", "Jeddah", "Baku", "Melbourne", "Miami", "LasVegas")  # race walls are put up each year: the map shows others
TRAP = {("natural", "sand"), ("surface", "gravel"), ("surface", "sand"), ("surface", "fine_gravel")}
A, G, T = "asphalt", "gravel", "grass"
# [E] all of it: beside straights and inside bends; outside bends; barrier in m beside straights and outside bends.
# The last band reaches to the barrier. Monza, Silverstone and Suzuka have their gravel mapped, so the rest has none.
BESIDE = {
    "Monza": ([(T, 0)], [(A, 12), (T, 0)], 8, 30), "Silverstone": ([(T, 0)], [(A, 0)], 15, 35),
    "Spa": ([(T, 0)], [(A, 8), (G, 0)], 8, 25), "Suzuka": ([(T, 0)], [(T, 0)], 8, 25),
    "Melbourne": ([(T, 0)], [(T, 3), (G, 0)], 5, 20), "Catalunya": ([(T, 0)], [(A, 6), (G, 0)], 10, 35),
    "Budapest": ([(T, 0)], [(A, 0)], 10, 30), "Spielberg": ([(T, 0)], [(A, 0)], 7, 25),
    "Sakhir": ([(A, 0)], [(A, 0)], 10, 35), "YasMarina": ([(A, 0)], [(A, 0)], 8, 25),
    "Montreal": ([(T, 0)], [(A, 0)], 3, 10), "Austin": ([(A, 3), (T, 0)], [(A, 0)], 10, 35),
    "Monaco": ([(A, 0)], [(A, 0)], 1.5, 3), "Singapore": ([(A, 0)], [(A, 0)], 1.5, 6),
    "Jeddah": ([(A, 0)], [(A, 0)], 1.5, 6), "Baku": ([(A, 0)], [(A, 0)], 1.5, 6),
    "Shanghai": ([(A, 4), (T, 0)], [(A, 0)], 10, 35), "MexicoCity": ([(T, 0)], [(A, 0)], 8, 25),
    "SaoPaulo": ([(T, 0)], [(A, 0)], 6, 20), "Imola": ([(T, 0)], [(T, 2), (G, 0)], 6, 20),
    "Lusail": ([(A, 3), (G, 0)], [(A, 3), (G, 0)], 15, 35), "Zandvoort": ([(T, 0)], [(T, 2), (G, 0)], 6, 18),
    "Miami": ([(A, 0)], [(A, 0)], 3, 12), "LasVegas": ([(A, 0)], [(A, 0)], 1.5, 8),
}
# Gravel that track/facts.py names [R]: (from, to) in m, side of the road (+1 left), bands. Their widths are [E].
PUBLISHED = {
    "Monza": [(906, 1010, 1, [(A, 3), (G, 3), (A, 0)]), (2118, 2215, 1, [(A, 3), (G, 3), (A, 0)])],
    "Melbourne": [(1850, 1960, 1, [(G, 0)])],
    "Catalunya": [(770, 940, 1, [(A, 8), (G, 0)])],
    "Budapest": [(1966, 2200, 1, [(G, 4), (A, 0)])],
    "Spielberg": [(2614, 2880, -1, [(A, 2), (G, 0)]), (3708, 3890, 1, [(A, 1), (G, 2.5), (A, 0)]),
                  (3940, 4090, 1, [(A, 1), (G, 2.5), (A, 0)])],
    "Shanghai": [(870, 1070, -1, [(A, 6), (G, 0)]), (3190, 3500, 1, [(A, 6), (G, 0)])],  # see walls.json
}
WALLS = json.loads((OUT / "walls.json").read_text(encoding="utf8"))["places"]
SIDE = {"left": 1, "right": -1}
SOURCE = {"R": "published", "derived": "derived", "E": "estimate"}


def dense(points: np.ndarray, step: float = 1.0) -> np.ndarray:
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    new = np.concatenate([[True], np.diff(d) > 1e-6])
    at = np.linspace(0, d[-1], max(2, int(round(d[-1] / step)) + 1))
    return np.column_stack([np.interp(at, d[new], points[new, k]) for k in (0, 1)])


def mapped(name: str, track) -> list[tuple[dict, np.ndarray]]:
    """(tags, points) of every mapped way, in the road's coordinates."""
    shapes = json.loads((LOCAL / "f1-circuits.geojson").read_bytes())["features"]
    outline = next(np.array(f["geometry"]["coordinates"])[:, :2] for f in shapes if f["properties"]["id"] == OUTLINES[name])
    first = outline.mean(axis=0)
    lat, a, e2 = np.radians(first[1]), 6378137.0, 0.00669437999014
    w = 1 - e2 * np.sin(lat) ** 2
    metres = lambda p: np.radians(np.asarray(p) - first) * [a / np.sqrt(w) * np.cos(lat), a * (1 - e2) / w**1.5]
    loop, tree = metres(outline)[:-1], cKDTree(track.centre)
    fits = [fit_line(p, track.centre) for p in (loop, loop[::-1])]
    # Drawn the wrong way round, a loop can shrink to a dot on the road, which is near it everywhere.
    m, shift = min((f for f in fits if abs(np.sqrt(abs(np.linalg.det(f[0]))) - 1) < SAME_SIZE),
                   key=lambda f: np.median(tree.query(dense(loop, 5.0) @ f[0].T + f[1])[0]))
    ways = json.loads((LOCAL / "osm" / f"{name}.json").read_text(encoding="utf8"))["elements"]
    return [(e.get("tags", {}), metres([[p["lon"], p["lat"]] for p in e["geometry"]]) @ m.T + shift) for e in ways if "geometry" in e]


def road_shift(track, ways) -> np.ndarray:
    """Per station: m to the left of our centreline at which the map draws the circuit; 0 where it has none of its own."""
    roads = [dense(p) for t, p in ways if t.get("highway") == "raceway" and "pit" not in (t.get("name", "") + t.get("raceway", "")).lower()]
    if not roads:
        return np.zeros(len(track.s))
    roads = np.vstack(roads)
    distance, i = cKDTree(roads).query(track.centre)
    off = ((roads[i] - track.centre) * track.normal).sum(1)
    known = (distance < ROAD_WITHIN_M) & (np.abs(off) > 0.8 * distance)
    if known.mean() < 0.3:
        return np.zeros(len(off))
    filled, step = np.interp(track.s, track.s[known], off[known], period=track.length), track.length / len(off)
    return gaussian_filter1d(median_filter(filled, int(ROAD_SMOOTH_M / step) | 1, mode="wrap"), ROAD_SMOOTH_M / 2 / step, mode="wrap")


def crossings(start: np.ndarray, way: np.ndarray, line: np.ndarray) -> np.ndarray:
    """(rays, segments): m along each ray at which it crosses each piece of a line, inf where it does not."""
    a, d = line[:-1], np.diff(line, axis=0)
    rel = a[None] - start[:, None]
    cross = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    den = cross(way[:, None], d[None])
    with np.errstate(divide="ignore", invalid="ignore"):
        t, u = cross(rel, d[None]) / den, cross(rel, way[:, None]) / den
    return np.where((t >= 0) & (u >= 0) & (u < 1), t, np.inf)


def inside(start, way, areas) -> list[list[tuple[float, float]]]:
    """Per ray: the (from, to) stretches that lie within any of the areas, in order and joined."""
    found = [[] for _ in start]
    for area in areas:
        hits = np.sort(crossings(start, way, area), axis=1)
        for k in np.flatnonzero(np.isfinite(hits[:, 0])):
            row = hits[k][np.isfinite(hits[k])]
            if len(row) % 2:  # the ray starts within it
                row = np.insert(row, 0, 0.0)
            found[k] += [(float(a), float(b)) for a, b in row.reshape(-1, 2)]
    return [_joined(sorted(f)) for f in found]


def _joined(pieces):
    out = []
    for a, b in pieces:
        if out and a <= out[-1][1] + 0.3:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def other_road(track, at, start, way, width) -> np.ndarray:
    """m beyond the edge at which half the way to another piece of the circuit is reached."""
    line = np.vstack([track.centre, track.centre[:1]])
    t = crossings(start, way, line)
    far = np.abs((track.s[None] - at[:, None] + track.length / 2) % track.length - track.length / 2) > 60
    return (np.where(far, t, np.inf).min(1) - width) / 2


def bridged(values: np.ndarray) -> np.ndarray:
    """Short holes (NaN) between two known values filled in."""
    out, n, known = values.copy(), len(values), np.flatnonzero(np.isfinite(values))
    for a, b in zip(known, np.roll(known, -1)):
        hole = (b - a) % n
        if 1 < hole <= GAP_M / STEP_M:
            k = np.arange(1, hole)
            out[(a + k) % n] = values[a] + (values[b] - values[a]) * k / hole
    return out


def published(name, side, at, away, source) -> tuple[np.ndarray, np.ndarray]:
    """The same with the barriers of walls.json, which may stand nearer than LEAST_BARRIER_M."""
    for place in WALLS.get(name, ()):
        if SIDE[place["side"]] == side:
            here = (at >= place["from"]) & (at <= place["to"])
            away, source = np.where(here, place["m"], away), np.where(here, SOURCE[place["mark"]], source)
    return away, source


def before_stands(ways, start, way, width, away, source) -> tuple[np.ndarray, np.ndarray]:
    """A barrier that nobody mapped stands in front of a grandstand that somebody did."""
    stands = [p for t, p in ways if t.get("building") == "grandstand"]
    if not stands:
        return away, source
    hits = np.min([crossings(start, way, p).min(1) for p in stands], axis=0) - width
    front = np.where(hits > 0, np.maximum(hits - STAND_M, LEAST_BARRIER_M), np.inf)
    nearer = (source == "estimate") & (front < away)
    return np.where(nearer, front, away), np.where(nearer, "derived", source)


def barriers(name, seen, limit, outside) -> tuple[np.ndarray, np.ndarray]:
    """(m beyond the edge, source) per ray of one side."""
    guess = np.where(outside, BESIDE[name][3], BESIDE[name][2]).astype(float)
    if name in TEMPORARY:
        seen = np.where(seen <= guess, seen, np.nan)
    known, filled = np.isfinite(seen), bridged(seen)
    for group in (outside, ~outside):
        if name not in TEMPORARY and known[group].mean() > ENOUGH:
            guess[group] = np.median(seen[group & known])
    source = np.where(known, "osm", np.where(np.isfinite(filled), "bridged", "estimate"))
    away = np.where(np.isfinite(filled), filled, guess)
    source = np.where(limit < away, "estimate", source)
    return np.maximum(np.minimum(away, limit), LEAST_BARRIER_M), source


def bands(usual, gravel, paved, barrier: float) -> tuple[list, str]:
    """Surfaces from the edge to the barrier, beginning with a verge of asphalt, and the source."""
    found, source = _ground(usual, gravel, paved, barrier)
    if found[0][0] != A or found[0][1] < VERGE_M:
        found = [(A, VERGE_M)] + [(kind, edge) for kind, edge in found[found[0][0] == A:] if edge > VERGE_M + 0.3]
    found = found[:MOST_BANDS]
    return found[:-1] + [(found[-1][0], barrier)], source


def _ground(usual, gravel, paved, barrier: float) -> tuple[list, str]:
    """Surfaces from the edge to the barrier, each with its outer edge in m, and the source."""
    cut = [(a, b, G) for a, b in gravel] or [(a, b, A) for a, b in paved]
    cut = [(max(a, 0.0), min(b, barrier), kind) for a, b, kind in cut if min(b, barrier) - max(a, 0.0) > THIN_M]
    if not cut:
        edge, out = 0.0, []
        for kind, width in usual:
            edge = barrier if not width else min(edge + width, barrier)
            out.append((kind, edge))
            if edge >= barrier:
                break
        return out, "estimate"
    out, edge, rest = [], 0.0, T if cut[0][2] == A or usual[0][0] == T else usual[0][0]
    for a, b, kind in cut:
        if a - edge > THIN_M / 2:
            out.append((rest, a))
        out.append((kind, b))
        edge = b
    if barrier - edge > THIN_M:
        out.append((T if rest == T else A, barrier))
    out[-1] = (out[-1][0], barrier)
    return out, "osm"


def build(name: str) -> tuple[list[str], dict]:
    track, _, _ = load_track_v2(name)
    ways, n = mapped(name, track), int(round(track.length / STEP_M))
    at = np.arange(n) * track.length / n
    i = np.searchsorted(track.s, at, side="right") - 1
    off = road_shift(track, ways)[i]
    start, normal = track.centre[i] + track.normal[i] * off[:, None], track.normal[i]
    walls = [p for t, p in ways if t.get("barrier") not in (None, "kerb", "fence") and t.get("leisure") != "track"]
    closed = [(t, p) for t, p in ways if len(p) > 3 and np.allclose(p[0], p[-1]) and "barrier" not in t]
    traps = [p for t, p in closed if TRAP & set(t.items())]
    paved = [p for t, p in closed if t.get("area:highway") == "raceway" and t.get("leisure") is None]
    bend = gaussian_filter1d(track.curvature, 5, mode="wrap")
    rows, report, widths = [], {"map_shift_p95_m": round(float(np.percentile(np.abs(off), 95)), 1)}, []
    for side, width in ((1, track.w_left[i]), (-1, track.w_right[i])):
        way = normal * side
        hits = np.min([crossings(start, way, p).min(1) for p in walls], axis=0) if walls else np.full(n, np.inf)
        seen = np.where((hits > width - 0.5) & (hits - width < REACH_M), np.maximum(hits - width, LEAST_BARRIER_M), np.nan)
        turning = (bend * -side > BEND).astype(int)
        step = track.length / len(bend)
        size = int((BEFORE_M + AFTER_M) / step) | 1
        outside = maximum_filter1d(turning, size, mode="wrap", origin=int((AFTER_M - BEFORE_M) / 2 / step))[i] > 0
        inner = np.where(bend[i] * side > 0, np.abs(track.curvature[i]), 0.0)
        room = np.where(inner > 0, 0.8 / np.maximum(inner, 1e-9) - width, np.inf)
        limit = other_road(track, at, start, way, width)
        barrier, source = before_stands(ways, start, way, width, *barriers(name, seen, limit, outside))
        barrier, source = published(name, side, at, barrier, source)
        barrier = np.minimum(barrier, np.maximum(limit, LEAST_BARRIER_M))
        ground = np.maximum(np.minimum(barrier, room), np.minimum(barrier, LEAST_BARRIER_M))  # the bands end where they would meet; no wall is there
        sand, tar = inside(start, way, traps), inside(start, way, paved)
        widths += [t[0][1] - w for t, w in zip(tar, width) if t and t[0][0] == 0]
        for k in range(n):
            usual = BESIDE[name][1 if outside[k] else 0]
            usual = next((b for a, z, where, b in PUBLISHED.get(name, ()) if where == side and a <= at[k] <= z), usual)
            beyond = [[(a - width[k], b - width[k]) for a, b in p[k]] for p in (sand, tar)]
            found, origin = bands(usual, *beyond, ground[k])
            cells = [f"{kind},{edge:.1f}" for kind, edge in found] + [","] * (MOST_BANDS - len(found))
            rows.append(f"{at[k]:.1f},{side},{','.join(cells)},{width[k]:.2f},{barrier[k]:.1f},{origin},{source[k]}")
    parts = [r.split(",") for r in rows]
    share = lambda column, kind: round(float(np.mean([p[column] == kind for p in parts])), 3)
    report |= {"barrier_mapped": share(-1, "osm"), "barrier_bridged": share(-1, "bridged"),
               "barrier_published": share(-1, "published"), "barrier_derived": share(-1, "derived"), "surface_mapped": share(-2, "osm"),
               "gravel_somewhere": round(float(np.mean([G in p for p in parts])), 3),
               "barrier_m": [round(float(v), 1) for v in np.percentile([float(p[-3]) for p in parts], (5, 50, 95))]}
    if widths:
        report["area_edge_beyond_ours_m"] = [round(float(v), 1) for v in np.percentile(widths, (5, 25, 50, 75, 95))]
        report["area_share"] = round(len(widths) / len(rows), 2)
    return rows, report | {"road": road_key(track)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=[*CIRCUITS, *WAITING], default=list(CIRCUITS))
    OUT.mkdir(parents=True, exist_ok=True)
    book = OUT / "circuits.json"
    about = json.loads(book.read_text()) if book.exists() else {}
    head = ("# (c) OpenStreetMap contributors, ODbL 1.0: see SOURCE.md\n# s_m,side (+1 left),"
            + ",".join(f"surface{k},until{k}_m" for k in range(1, MOST_BANDS + 1)) + ",road_m,barrier_m,surface_source,barrier_source\n")
    for name in parser.parse_args().only:
        rows, about[name] = build(name)
        (OUT / f"{name}.csv").write_text(head + "\n".join(rows) + "\n", encoding="utf8")
        print(name, {k: v for k, v in about[name].items() if k != "road"}, flush=True)
    book.write_text(json.dumps(dict(sorted(about.items())), indent=1) + "\n")


if __name__ == "__main__":
    main()
