"""Height and banking of a circuit from a laser survey of the ground.

    .venv/Scripts/python.exe tools/build_heights.py Austin [--raster FILE] [--write [--banking]]

--raster: a 1 m terrain model as GeoTIFF or .asc, in UTM metres (Zandvoort: in those of the Dutch grid, as AHN comes). Austin and Miami need
none: of the USGS tile only the part round the circuit is read over the network, about 20 MB, and kept in data/local/heights.
Prints how the survey compares with the heights we have. With --write the height goes into
data/tracks_v2/<circuit>.csv, with --banking also the banking beyond the usual fall of a road (`beyond_usual`); the rest stays.

Banking is the slope of a plane through the points of the road round each station, so a crown in the middle cancels out. The survey
is laid on our road with the f1-circuits outline and, where OpenStreetMap has the road, moved on to it (tools/build_runoff.py).
"""
import argparse
import json

import numpy as np
from build_runoff import dense
from build_tracks import DATA, fit_line
from fetch_maps import LOCAL, OUTLINES
from raster import open_raster
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from f1sim.track.model import Track

USGS = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/"
SURVEYS = {  # public domain, U.S. Geological Survey, 3D Elevation Program
    "Austin": USGS + "TX_Central_B1_2017/TIFF/USGS_one_meter_x63y334_TX_Central_B1_2017.tif",      # flown January to March 2017
    "Miami": USGS + "FL_MiamiDade_D23/TIFF/USGS_1M_17_x57y288_FL_MiamiDade_D23.tif",               # December 2023 to May 2024
}
AROUND_M = 60.0
ACROSS = 0.8               # share of the half width that the plane is laid through: kerbs and verges stay out
ALONG_M = 6.0              # and this far before and behind the station
RAYS = 13
HEIGHT_SMOOTH_M, BANK_SMOOTH_M = 4.0, 8.0  # one standard deviation; a banking must run out over tens of metres to be built
SMOOTHEST_M = 0.10         # rms of the points about the plane above which something else than road was measured
MOST_SLOPE = 0.36          # tan 20 degrees: no Formula 1 circuit is steeper across
USUAL_BANK = float(np.degrees(np.arctan(0.0225)))  # 1.3 degrees: Appendix O 7.5 asks for 1.5 to 3% so that rain runs off [R]
A, E2 = 6378137.0, 0.00669437999014


def utm(lon_lat: np.ndarray, lon0: float | None = None) -> np.ndarray:
    """East and north in the UTM zone of the first point (or about `lon0`, degrees), good to a few mm (Snyder 1987, 8-9 to 8-13)."""
    lon, lat = np.radians(np.asarray(lon_lat, dtype=float)).T
    middle = np.radians((np.degrees(lon[0]) // 6) * 6 + 3 if lon0 is None else lon0)
    second = E2 / (1 - E2)
    n, t = A / np.sqrt(1 - E2 * np.sin(lat) ** 2), np.tan(lat) ** 2
    c, a = second * np.cos(lat) ** 2, np.cos(lat) * (lon - middle)
    m = A * ((1 - E2 / 4 - 3 * E2**2 / 64 - 5 * E2**3 / 256) * lat - (3 * E2 / 8 + 3 * E2**2 / 32 + 45 * E2**3 / 1024) * np.sin(2 * lat)
             + (15 * E2**2 / 256 + 45 * E2**3 / 1024) * np.sin(4 * lat) - 35 * E2**3 / 3072 * np.sin(6 * lat))
    east = n * (a + (1 - t + c) * a**3 / 6 + (5 - 18 * t + t**2 + 72 * c - 58 * second) * a**5 / 120)
    north = m + n * np.tan(lat) * (a**2 / 2 + (5 - t + 9 * c + 4 * c**2) * a**4 / 24
                                   + (61 - 58 * t + t**2 + 600 * c - 330 * second) * a**6 / 720)
    return np.column_stack([0.9996 * east + 5e5, 0.9996 * north + (1e7 if lat.mean() < 0 else 0.0)])


# Terms of the Dutch grid: power of the latitude, power of the longitude, metres
RD_EAST = ((0, 1, 190094.945), (1, 1, -11832.228), (2, 1, -114.221), (0, 3, -32.391), (1, 0, -0.705), (3, 1, -2.340), (1, 3, -0.608))
RD_NORTH = ((1, 0, 309056.544), (0, 2, 3638.893), (2, 0, 73.077), (1, 2, -157.984), (3, 0, 59.788), (0, 1, 0.433), (2, 2, -6.439))


def dutch(lon_lat: np.ndarray) -> np.ndarray:
    """East and north in the Dutch grid (RD New, EPSG:28992), good to 0.3 m (Schreutelkamp and Strang van Hees 2001)."""
    lon, lat = np.asarray(lon_lat, dtype=float).T
    x, y = 0.36 * (lat - 52.1551744), 0.36 * (lon - 5.38720621)
    east, north = (sum(k * x**p * y**q for p, q, k in terms) for terms in (RD_EAST, RD_NORTH))
    return np.column_stack([155000.0 + east, 463000.0 + north])


GRIDS = {"Zandvoort": dutch}  # every other circuit: utm


class OnMap:
    """Turns points of our road into the survey's metres."""

    def __init__(self, track: Track, loop: np.ndarray, roads: list[np.ndarray]):
        """`loop`: outline of the circuit, `roads`: its mapped ways, both in the survey's metres."""
        self.first, tree = loop.mean(axis=0), cKDTree(track.centre)
        fits = [fit_line(p - self.first, track.centre) for p in (loop, loop[::-1])]
        fits = [f for f in fits if abs(np.sqrt(abs(np.linalg.det(f[0]))) - 1) < 0.02]
        self.m, self.shift = min(fits, key=lambda f: np.median(tree.query(dense(loop - self.first, 5.0) @ f[0].T + f[1])[0]))
        self.off = np.zeros(len(track.s))
        if roads:
            laid = np.vstack([dense(r - self.first) @ self.m.T + self.shift for r in roads])
            distance, i = cKDTree(laid).query(track.centre)
            left, known = ((laid[i] - track.centre) * track.normal).sum(1), distance < 5.0
            middle = 0.5 * (track.w_left - track.w_right)  # of the road between the edges we have
            if known.mean() > 0.5:
                filled = np.interp(track.s, track.s[known], (left - middle)[known], period=track.length)
                self.off = gaussian_filter1d(filled, 15.0 * len(filled) / track.length, mode="wrap")

    def __call__(self, points: np.ndarray) -> np.ndarray:
        return (points - self.shift) @ np.linalg.inv(self.m).T + self.first


def surveyed(track: Track, survey, on_map: OnMap) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(height in m, banking in degrees with + where the left edge is higher, rms about the plane in m) at each station."""
    centre = on_map(track.centre)
    low, high = centre.min(axis=0) - AROUND_M, centre.max(axis=0) + AROUND_M
    cells, west, north, size = survey.window(*low, *high)
    share = np.linspace(-ACROSS, ACROSS, RAYS)
    lateral = np.where(share > 0, share * track.w_left[:, None], share * track.w_right[:, None])
    points = track.centre[:, None] + track.normal[:, None] * (lateral + on_map.off[:, None])[..., None]
    spots = on_map(points.reshape(-1, 2))
    z = map_coordinates(cells, [(north - spots[:, 1]) / size, (spots[:, 0] - west) / size], order=1, cval=np.nan).reshape(len(centre), RAYS)
    reach, n = int(round(ALONG_M * len(centre) / track.length)), len(centre)
    near = (np.arange(n)[:, None] + np.arange(-reach, reach + 1)) % n
    along = np.arange(-reach, reach + 1) * track.length / n
    return _planes(z[near], lateral[near], along)


def _planes(z: np.ndarray, lateral: np.ndarray, along: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, bank, rough = (np.full(len(z), np.nan) for _ in range(3))
    for i in range(len(z)):
        x = np.column_stack([np.ones(z[i].size), np.repeat(along, z.shape[2]), lateral[i].ravel(), np.repeat(along**2, z.shape[2])])
        y, good = z[i].ravel(), np.isfinite(z[i].ravel())
        if good.sum() < 0.7 * len(y):
            continue
        found = np.linalg.lstsq(x[good], y[good], rcond=None)[0]
        height[i], bank[i], rough[i] = found[0], np.degrees(np.arctan(found[2])), np.sqrt(np.mean((y[good] - x[good] @ found) ** 2))
    return height, bank, rough


def cleaned(track: Track, height, bank, rough) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth profiles, and where they were measured. Bridges and their banks are left out and bridged over."""
    good = np.isfinite(rough) & (rough < SMOOTHEST_M) & (np.abs(np.tan(np.radians(bank))) < MOST_SLOPE)
    if good.mean() < 0.8:
        raise ValueError(f"only {good.mean():.0%} of the road was found in the survey: wrong place or wrong grid?")
    fill = lambda x, smooth: gaussian_filter1d(np.interp(track.s, track.s[good], x[good], period=track.length),
                                               smooth * len(x) / track.length, mode="wrap")
    return fill(height, HEIGHT_SMOOTH_M), fill(bank, BANK_SMOOTH_M), good


def beyond_usual(bank: np.ndarray) -> np.ndarray:
    """The banking that is more than the fall of every road.

    The other circuits have 0 where nothing is published, though their roads fall too, and the tyre grip was fitted on them so. With
    the whole fall two circuits would count it twice."""
    return np.sign(bank) * np.maximum(np.abs(bank) - USUAL_BANK, 0.0)


def map_of(name: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Outline and race roads of the circuit, longitude and latitude."""
    shapes = json.loads((LOCAL / "f1-circuits.geojson").read_bytes())["features"]
    loop = next(np.array(f["geometry"]["coordinates"])[:-1, :2] for f in shapes if f["properties"]["id"] == OUTLINES[name])
    ways = json.loads((LOCAL / "osm" / f"{name}.json").read_text(encoding="utf8"))["elements"]
    roads = [np.array([[p["lon"], p["lat"]] for p in w["geometry"]]) for w in ways if w.get("tags", {}).get("highway") == "raceway"
             and "pit" not in (w["tags"].get("name", "") + w["tags"].get("raceway", "")).lower()]
    return loop, roads


class Kept:
    """The part of the survey that was read once, on disk."""

    def __init__(self, name: str, source: str):
        self.path, self.source = LOCAL / "heights" / f"{name}.npz", source

    def window(self, *box):
        if not self.path.exists():
            cells, west, north, size = open_raster(self.source).window(*box)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.path, cells=cells.astype(np.float32), place=(west, north, size))
        with np.load(self.path) as kept:
            return kept["cells"].astype(float), *map(float, kept["place"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("circuit", choices=OUTLINES)
    parser.add_argument("--raster", help="a .tif or .asc file of your own")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--banking", action="store_true", help="write the banking too")
    args = parser.parse_args()
    if not args.raster and args.circuit not in SURVEYS:
        parser.error(f"no survey is known for {args.circuit}; download one and name it with --raster")
    path = DATA / "tracks_v2" / f"{args.circuit}.csv"
    table = np.loadtxt(path, delimiter=",", comments="#")
    track = Track.from_centreline(args.circuit, table[:, :2], table[:, 2], table[:, 3])
    (loop, roads), metres = map_of(args.circuit), GRIDS.get(args.circuit, utm)
    survey = open_raster(args.raster) if args.raster else Kept(args.circuit, SURVEYS[args.circuit])
    height, bank, good = cleaned(track, *surveyed(track, survey, OnMap(track, metres(loop), [metres(r) for r in roads])))
    step = np.hypot(*(np.roll(table[:, :2], -1, axis=0) - table[:, :2]).T)
    at = np.concatenate([[0.0], np.cumsum(step)[:-1]]) * track.length / step.sum()
    z, tilt = (np.interp(at, track.s, x, period=track.length) for x in (height, bank))
    z -= z[0]
    away = z - table[:, 4]
    print(f"{args.circuit}: measured on {good.mean():.0%} of the lap; range {np.ptp(z):.1f} m, was {np.ptp(table[:, 4]):.1f}; "
          f"difference rms {np.std(away):.2f} m, most {np.abs(away - np.median(away)).max():.2f} m; "
          f"banking 5/50/95% {np.percentile(tilt, [5, 50, 95]).round(1)} degrees")
    for start in range(0, int(track.length), 250):
        here = (at >= start) & (at < start + 250)
        print(f"  {start:5} m  banking {tilt[here].min():+5.1f} to {tilt[here].max():+5.1f}")
    if args.write:
        table[:, 4] = z
        if args.banking:
            table[:, 5] = beyond_usual(tilt)
        table[:, 4:] += 0.0  # no minus zero in the file
        with open(path, "w", newline="") as file:
            file.write("# x_m,y_m,w_tr_right_m,w_tr_left_m,z_m,banking_deg\n")
            file.writelines(",".join(f"{v:.6f}" for v in row) + "\n" for row in table)


if __name__ == "__main__":
    main()
