"""Build data/tracks_v2: current layouts of 24 circuits with height and banking.

    .venv/Scripts/python.exe tools/build_tracks.py [--geojson FILE] [--only NAME ...]

Needs data/tracks (TUMFTM), data/reference (tools/fetch_real_laps.py) and the f1-circuits GeoJSON, which is
downloaded at a fixed version unless --geojson is given. Prints the DRS zones for catalog_v2.py.
See data/tracks_v2/SOURCE.md for sources, licences and what is estimated.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, label, median_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from f1sim.track.model import Track  # noqa: E402

DATA = ROOT / "data"
GEOJSON = "https://raw.githubusercontent.com/bacinger/f1-circuits/fda4a2f74728fa033c81ba8d3b628966a4a095d2/f1-circuits.geojson"
GEOJSON_SHA256 = "71b8ca6b456994c34320f39c1f5682a09cab87f632e4eb3f5b318106ba609c63"
UNCHANGED = ("Monza", "Silverstone", "Spa", "Suzuka", "Budapest", "Spielberg", "Sakhir", "Montreal", "Austin")
UNCHANGED_LATER = ("Shanghai", "MexicoCity", "SaoPaulo")  # also as TUMFTM drew them, but not in `clock_offset`
# TUMFTM begins Mexico City at the line where the race starts. Laps are timed at another one, over 200 m before it (FIA
# circuit map 2025), and that is where the other circuits begin.
BEGINS_AT_THE_GRID = ("MexicoCity",)
# name: (id in the GeoJSON, drawn against the driving direction, FIA reference width in metres)
REBUILT = {"YasMarina": ("ae-2009", False, 12), "Melbourne": ("au-1953", False, 11), "Catalunya": ("es-1991", False, 11),
           "Monaco": ("mc-1929", False, 10), "Singapore": ("sg-2008", True, 9), "Jeddah": ("sa-2021", False, 12),
           "Baku": ("az-2016", False, 9), "Imola": ("it-1953", False, 10), "Lusail": ("qa-2004", False, 12),
           "Miami": ("us-2022", False, 12), "LasVegas": ("us-2023", False, 13), "Zandvoort": ("nl-1948", False, 10)}
SAME_START_AS_BEFORE = ("YasMarina", "Melbourne", "Catalunya")  # the old data holds the start line
BANKING = {"Jeddah": 12.0, "YasMarina": 5.0}  # degrees, in the longest left-hand bend (turn 13 and turn 9)
# Where several bends are banked: (about the middle, metres from the line; degrees). The outside edge is the higher one.
BANKED_BENDS = {"Zandvoort": ((900, 12.0), (3800, 18.0))}  # turns 3 and 14
# False dip of 3-4 m in the recorded height on Suzuka's bridge (metres from the line): left out
WRONG_HEIGHT = {"Suzuka": (4899, 4938)}
STEP_M = 2.5
SHORTEST_BEND_M = 30.0       # wavelength; a 12 m radius hairpin is about 75 m
MAX_WIDENING_M = 2.5         # most that each side may exceed half the reference width
CORRECTED_TO_M = 0.5
SETTLE_PASSES = 40
CORRECTION_SMOOTH_M = 20.0
CORRECTION_PASSES = 12
HEIGHT_SMOOTH_M = 15.0
BANKING_RAMP_M = 15.0
DRS_OPEN = (10, 12, 14)
DRS_JOIN_M, DRS_SHORTEST_M = 50, 100


def read_lap(name: str) -> dict:
    """The real lap with its closing overlap: t seconds, xyz metres, drs open or not."""
    d = np.genfromtxt(DATA / "reference" / f"{name}.csv", delimiter=",", names=True)
    lap_s = json.loads((DATA / "reference" / "laps.json").read_text())[name]["lap_s"]
    return {"t": d["time"], "xy": np.column_stack([d["x"], d["y"]]), "z": d["z"],
            "open": np.isin(d["drs"], DRS_OPEN), "lap_s": lap_s}


def read_geojson(path: Path | None) -> dict:
    if path:
        raw = path.read_bytes()
    else:
        with urlopen(GEOJSON, timeout=60) as reply:
            raw = reply.read()
    if hashlib.sha256(raw).hexdigest() != GEOJSON_SHA256:
        raise ValueError("the GeoJSON is not the version this script was written for")
    return {f["properties"]["id"]: np.array(f["geometry"]["coordinates"])[:, :2] for f in json.loads(raw)["features"]}


def to_metres(lon_lat: np.ndarray) -> np.ndarray:
    """East and north of the first point, with the WGS84 radii at that latitude."""
    lat = np.radians(lon_lat[:, 1].mean())
    a, e2 = 6378137.0, 0.00669437999014
    w = 1 - e2 * np.sin(lat) ** 2
    scale = np.array([a / np.sqrt(w) * np.cos(lat), a * (1 - e2) / w**1.5])
    return np.radians(lon_lat - lon_lat[0]) * scale


def resample(points: np.ndarray, n: int) -> np.ndarray:
    closed = np.vstack([points, points[:1]])
    knots = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
    u = np.linspace(0, knots[-1], n, endpoint=False)
    return np.column_stack([np.interp(u, knots, closed[:, k]) for k in (0, 1)])


def loop_length(points: np.ndarray) -> float:
    return float(np.hypot(*(np.roll(points, -1, axis=0) - points).T).sum())


def similarity(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares scaled rotation m and shift t with a @ m.T + t close to b."""
    a0, b0 = a - a.mean(0), b - b.mean(0)
    u, sizes, vt = np.linalg.svd(a0.T @ b0)
    flip = np.array([1, np.sign(np.linalg.det(vt.T @ u.T))])
    m = (vt.T * flip) @ u.T * (sizes * flip).sum() / (a0**2).sum()
    return m, b.mean(0) - m @ a.mean(0)


def fit_line(moving: np.ndarray, road: np.ndarray, keep: float = 90) -> tuple[np.ndarray, np.ndarray]:
    """Scaled rotation and shift that lay a driven loop on a road, ignoring the worst (100 - keep) %."""
    n = 400
    a, b = resample(moving, n), resample(road, n)
    best = (np.inf, None)
    for shift in range(0, n, 4):
        target = np.roll(b, -shift, axis=0)
        m, t = similarity(a, target)
        best = min(best, (float(((a @ m.T + t - target) ** 2).sum()), (m, t)), key=lambda item: item[0])
    m, t = best[1]
    dense = resample(road, int(loop_length(road)))
    tree = cKDTree(dense)
    for _ in range(60):
        distance, nearest = tree.query(moving @ m.T + t)
        good = distance <= np.percentile(distance, keep)
        m, t = similarity(moving[good], dense[nearest[good]])
    return m, t


def lay_lap_on(track: Track, lap: dict) -> tuple[dict, float]:
    """The lap moved into the road's coordinates, and the scale that needed.

    First against the centreline, then (a racing line is no centreline) to be off the road as little as
    possible. One scale for the whole lap: the tracking data is up to 1 % off in size on some circuits.
    """
    inside = (lap["t"] >= 0) & (lap["t"] <= lap["lap_s"])  # exactly one loop, without the overlap
    raw = lap["xy"]
    m, t = fit_line(raw[inside], track.centre)
    for _ in range(SETTLE_PASSES):
        here = raw @ m.T + t
        s, lateral = place_lap(track, {**lap, "xy": here})
        pull = -np.clip(outside(track, s, lateral), -1, 1)  # a few far-off samples must not decide
        if np.abs(pull).max() < 0.05:
            break
        normal = np.column_stack([np.interp(s, track.s, track.normal[:, k], period=track.length) for k in (0, 1)])
        m, t = similarity(raw, here + normal * pull[:, None])
    return {**lap, "xy": raw @ m.T + t}, float(np.sqrt(abs(np.linalg.det(m))))


def place_lap(track: Track, lap: dict) -> tuple[np.ndarray, np.ndarray]:
    """Unwrapped distance and lateral offset of every sample of a lap laid on this road."""
    hint, s, lateral = None, [], []
    for x, y in lap["xy"]:
        p = track.project(x, y, hint_s=hint)
        s.append(p.s if hint is None else s[-1] + track.wrap_delta(p.s - hint))
        lateral.append(p.lateral)
        hint = p.s
    s = np.array(s)
    s -= track.length * round(np.interp(0, lap["t"], s) / track.length)  # near 0 when the lap begins
    return s, np.array(lateral)


def outside(track: Track, s: np.ndarray, lateral: np.ndarray) -> np.ndarray:
    """Signed metres beyond the edge, positive beyond the left one, 0 on the road."""
    right, left = np.array([track.widths_at(v) for v in s]).T
    return np.maximum(lateral - left, 0) + np.minimum(lateral + right, 0)


def metres_outside(track: Track, lap: dict) -> np.ndarray:
    s, lateral = place_lap(track, lay_lap_on(track, lap)[0])
    return np.abs(outside(track, s, lateral))


def low_pass(points: np.ndarray, spacing: float) -> np.ndarray:
    """Remove bends shorter than SHORTEST_BEND_M from an evenly spaced loop (drawing noise)."""
    waves_per_m = np.fft.rfftfreq(len(points), spacing)
    gain = 1 / (1 + (waves_per_m * SHORTEST_BEND_M) ** 6)
    return np.fft.irfft(np.fft.rfft(points, axis=0) * gain[:, None], len(points), axis=0)


def smooth_road(drawn: np.ndarray) -> np.ndarray:
    """Evenly spaced smooth centreline through the hand-drawn points."""
    closed = np.vstack([drawn, drawn[:1]])
    knots = np.concatenate([[0], np.cumsum(np.sqrt(np.hypot(*np.diff(closed, axis=0).T)))])
    curve = CubicSpline(knots, closed, bc_type="periodic")
    fine = curve(np.linspace(0, knots[-1], 20000, endpoint=False))
    road = resample(fine, int(round(loop_length(fine) / STEP_M)))
    return low_pass(road, STEP_M)


def on_loop(track: Track, s: np.ndarray, values: np.ndarray, smooth_m: float, grid: np.ndarray) -> np.ndarray:
    """Values measured along the lap (with overlap) as a smooth periodic profile at `grid`."""
    order = np.argsort(s)
    s, values = s[order], values[order]
    fine = np.arange(0, round(track.length)) * track.length / round(track.length)
    # The lap's ends overlap. Use the copy that is further from the end of the recording.
    first = np.interp(fine, s, values)
    again = np.interp(fine + track.length, s, values)
    weight = np.clip((s[-1] - track.length - fine) / max(s[-1] - track.length, 1), 0, 1) * 0.5
    late = np.interp(fine - track.length, s, values)
    late_weight = np.clip((fine - track.length - s[0]) / max(-s[0], 1), 0, 1) * 0.5
    late_weight = np.where(fine - track.length < s[0], 0, late_weight)
    merged = first * (1 - weight - late_weight) + again * weight + late * late_weight
    smooth = gaussian_filter1d(merged, smooth_m * len(fine) / track.length, mode="wrap")
    return np.interp(grid, fine, smooth, period=track.length)


def track_of(name: str, table: np.ndarray) -> Track:
    return Track.from_centreline(name, table[:, :2], table[:, 2], table[:, 3])


def move_road(name: str, road: np.ndarray, half: float, lap: dict) -> np.ndarray:
    """Shift the centreline where the real car drove further outside it than widening may explain."""
    for _ in range(CORRECTION_PASSES):
        track = track_of(name, np.column_stack([road, np.full((len(road), 2), half + MAX_WIDENING_M)]))
        s, lateral = place_lap(track, lap)
        excess = median_filter(outside(track, s, lateral), 3)
        if np.abs(excess).max() < CORRECTED_TO_M:
            break
        shift = on_loop(track, s, excess, CORRECTION_SMOOTH_M, track.s)
        moved = track.centre + track.normal * shift[:, None]
        road = low_pass(resample(moved, int(round(loop_length(moved) / STEP_M))), STEP_M)
    return road


def widen_road(name: str, road: np.ndarray, half: float, lap: dict) -> np.ndarray:
    """Table with the reference width, wider on the side where the real car drove beyond it."""
    table = np.column_stack([road, np.full((len(road), 2), half)])
    for _ in range(CORRECTION_PASSES):
        track = track_of(name, table)
        s, lateral = place_lap(track, lap)
        excess = outside(track, s, lateral)
        if np.abs(excess).max() < CORRECTED_TO_M:
            break
        at = np.arange(len(table)) * track.length / len(table)
        extra = [on_loop(track, s, np.maximum(side * excess, 0), CORRECTION_SMOOTH_M, at) for side in (-1, 1)]
        widths = np.minimum(table[:, 2:] + np.column_stack(extra), half + MAX_WIDENING_M)
        table = np.column_stack([table[:, :2], widths])
    return table


def start_at(table: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Begin the loop at the place on it nearest to `point`, and put the origin there."""
    at = np.arange(len(table) + 1)
    curve = CubicSpline(at, np.vstack([table, table[:1]]), bc_type="periodic")
    fine = np.linspace(0, len(table), len(table) * 50, endpoint=False)
    first = fine[np.argmin(np.hypot(*(curve(fine)[:, :2] - point).T))]
    return curve(first + at[:-1]) - [*curve(first)[:2], 0, 0]


def clock_offset() -> float:
    """Lap time at which the car passes the TUMFTM start line, median of nine circuits.

    Always the same nine: another one would move the start line of every rebuilt circuit."""
    offsets = []
    for name in UNCHANGED:
        track, _ = old_track(name)
        lap = read_lap(name)
        offsets.append(float(np.interp(0, place_lap(track, lay_lap_on(track, lap)[0])[0], lap["t"])))
    print("lap clock against known start lines, s:", np.round(offsets, 2), "median", round(float(np.median(offsets)), 3))
    return float(np.median(offsets))


def old_track(name: str) -> tuple[Track, np.ndarray]:
    table = np.loadtxt(DATA / "tracks" / f"{name}.csv", delimiter=",", comments="#")
    return track_of(name, table), table


def rebuild(name: str, shapes: dict, offset_s: float) -> np.ndarray:
    """x, y, width right, width left for a circuit drawn in the GeoJSON."""
    key, backwards, width = REBUILT[name]
    drawn = to_metres(shapes[key])[:-1]
    road = smooth_road(drawn[::-1] if backwards else drawn)
    lap, _ = lay_lap_on(track_of(name, np.column_stack([road, np.full((len(road), 2), width / 2)])), read_lap(name))
    table = widen_road(name, move_road(name, road, width / 2, lap), width / 2, lap)
    if name in SAME_START_AS_BEFORE:
        _, old = old_track(name)
        m, t = fit_line(old[:, :2], table[:, :2], keep=65)
        start = old[0, :2] @ m.T + t
    else:
        start = timing_line(lap, offset_s)
    return start_at(table, start)


def timing_line(lap: dict, offset_s: float) -> np.ndarray:
    return np.array([np.interp(offset_s, lap["t"], lap["xy"][:, k]) for k in (0, 1)])


def as_drawn(name: str, offset_s: float) -> np.ndarray:
    """x, y, width right, width left as TUMFTM has them, beginning at the timing line."""
    track, table = old_track(name)
    if name not in BEGINS_AT_THE_GRID:
        return table
    return start_at(table, timing_line(lay_lap_on(track, read_lap(name))[0], offset_s))


def banking_at(track: Track, degrees: float, grid: np.ndarray) -> np.ndarray:
    """Banking in the left-hand bend that turns furthest. Negative there: the right edge is higher."""
    smooth = gaussian_filter1d(track.curvature, 5, mode="wrap")
    runs, count = label(smooth > 1 / 250)
    turned = [smooth[runs == k].sum() for k in range(1, count + 1)]
    bend = runs == 1 + int(np.argmax(turned))
    s = track.s[bend]
    print(f"   banked bend {s[0]:.0f}-{s[-1]:.0f} m, turns {np.degrees(max(turned) * track.length / len(track.s)):.0f} degrees")
    distance = np.maximum(np.maximum(s[0] - grid, grid - s[-1]), 0)
    return -degrees * np.clip(1 - distance / (2 * BANKING_RAMP_M), 0, 1)


def banking_of_bends(track: Track, bends: tuple[tuple[float, float], ...], grid: np.ndarray) -> np.ndarray:
    """Banking in the bends nearest to the given places, to either side: positive in right-hand bends."""
    smooth = gaussian_filter1d(track.curvature, 5, mode="wrap")
    runs, count = label(np.abs(smooth) > 1 / 250)
    total = np.zeros(len(grid))
    for middle, degrees in bends:
        k = min(range(1, count + 1), key=lambda k: abs(track.s[runs == k].mean() - middle))
        s, turned = track.s[runs == k], np.degrees(smooth[runs == k].sum() * track.length / len(track.s))
        print(f"   banked bend {s[0]:.0f}-{s[-1]:.0f} m, turns {turned:+.0f} degrees (+ = left)")
        distance = np.maximum(np.maximum(s[0] - grid, grid - s[-1]), 0)
        total -= np.sign(turned) * degrees * np.clip(1 - distance / (2 * BANKING_RAMP_M), 0, 1)
    return total


def drs_zones(track: Track, s: np.ndarray, is_open: np.ndarray) -> list[tuple[int, int]]:
    """Open stretches as (start, end) metres. A zone that runs over the line has end < start."""
    n = int(track.length)
    grid = np.zeros(n, bool)
    for a, b, both in zip(s[:-1], s[1:], is_open[:-1] & is_open[1:]):
        if both:
            grid[np.arange(int(a), int(b) + 1) % n] = True
    turn = int(np.argmin(grid))  # begin in a closed place so that no zone is cut in two
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.roll(grid, -turn), [0]])))
    zones = []
    for a, b in edges.reshape(-1, 2):
        if zones and a - zones[-1][1] < DRS_JOIN_M:
            zones[-1][1] = b
        else:
            zones.append([a, b])
    return sorted((int((a + turn) % n), int((b + turn) % n)) for a, b in zones if b - a >= DRS_SHORTEST_M)


def write(name: str, columns: np.ndarray) -> None:
    out = DATA / "tracks_v2"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.csv", "w", newline="") as file:
        file.write("# x_m,y_m,w_tr_right_m,w_tr_left_m,z_m,banking_deg\n")
        csv.writer(file).writerows([f"{v:.6f}" for v in row] for row in columns)


def build(name: str, shapes: dict, offset_s: float) -> None:
    table = as_drawn(name, offset_s) if name in (*UNCHANGED, *UNCHANGED_LATER) else rebuild(name, shapes, offset_s)
    track = track_of(name, table)
    lap, scale = lay_lap_on(track, read_lap(name))
    s, lateral = place_lap(track, lap)
    closed = np.vstack([table[:, :2], table[:1, :2]])
    grid = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
    grid = grid[:-1] * track.length / grid[-1]
    first, last = WRONG_HEIGHT.get(name, (0, 0))
    good = (s <= first) | (s >= last)
    z = on_loop(track, s[good], lap["z"][good], HEIGHT_SMOOTH_M, grid)
    if name in BANKED_BENDS:
        banking = banking_of_bends(track, BANKED_BENDS[name], grid)
    else:
        banking = banking_at(track, BANKING[name], grid) if name in BANKING else np.zeros(len(grid))
    write(name, np.column_stack([table, z - z[0], banking]))
    report(track, lap, s, lateral, scale, z, grid)


def report(track, lap, s, lateral, scale, z, grid) -> None:
    over = np.abs(outside(track, s, lateral))
    gap = np.interp(track.length, s, lap["z"]) - np.interp(0, s, lap["z"])
    slope = np.diff(np.append(z, z[0])) / np.diff(np.append(grid, track.length))
    k = int(np.argmax(np.abs(track.curvature)))
    print(f"{track.name:12} length {track.length:.0f}  |offset| median {np.median(np.abs(lateral)):.1f} p95 {np.percentile(np.abs(lateral), 95):.1f}"
          f"  outside edge max {over.max():.1f}, >2 m {(over > 2).mean():.1%}  scale {scale:.4f}"
          f"  t0 at {np.interp(0, lap['t'], s):.0f} m\n   height range {np.ptp(z):.1f} (raw {np.ptp(lap['z']):.1f}, lap closes within {gap:+.2f})"
          f"  mean width {np.mean(track.w_left + track.w_right):.1f}  gradient {slope.min():+.1%} {slope.max():+.1%}  min radius {1 / abs(track.curvature[k]):.1f} at {track.s[k]:.0f} m"
          f"\n   drs_zones={tuple(drs_zones(track, s, lap['open']))}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--geojson", type=Path)
    known = [*UNCHANGED, *UNCHANGED_LATER, *REBUILT]
    parser.add_argument("--only", nargs="+", choices=known, default=known)
    args = parser.parse_args()
    shapes = read_geojson(args.geojson)
    offset_s = clock_offset()
    for name in args.only:
        build(name, shapes, offset_s)


if __name__ == "__main__":
    main()
