"""Edges of the circuits that had one width for the whole lap, from map evidence. Run after build_tracks.py.

    .venv/Scripts/python.exe tools/build_widths.py [--only NAME ...]

Needs data/local (tools/fetch_maps.py) and data/tracks. Rewrites only the two width columns of data/tracks_v2/<circuit>.csv: x, y,
height and every station stay, so what is tied to the road (pit lanes, run-off, lines) still belongs to it. The drawn line is only
the axis from which the edges are measured, so a road that the map places 2 m further left becomes wider on the left.
data/tracks_v2/widths.json says for every stretch where centre and width come from. No lap time and no driven line is used here.
(c) OpenStreetMap contributors, ODbL 1.0, for the centres and lanes. See data/tracks_v2/SOURCE.md.
"""
import argparse
import json
from dataclasses import dataclass

import numpy as np
from build_runoff import dense, mapped
from build_tracks import DATA, REBUILT, fit_line, old_track, track_of
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

OUT = DATA / "tracks_v2"
MEASURED_BEFORE = ("Catalunya", "YasMarina", "Melbourne")   # older layout measured by TUMFTM, most of the lap unchanged
STREETS = ("Baku", "Singapore")                             # run on public roads: their centre and lanes count too
CIRCUITS = (*MEASURED_BEFORE, *STREETS, "Imola", "Jeddah", "Lusail")  # not Monaco, Las Vegas: see SOURCE.md; Miami, Zandvoort: tools/measure_edges.py
LANE_M = 3.25             # m, a lane of a city road is 3.0 to 3.5 [R]
WALLS_TAKE_M = 1.0        # m, race walls and their feet stand on the road, both sides together [E]
MOST_M = 15.0             # m, no wider than this from lanes alone: more lanes are partly fenced off [E]
SAME_ROAD_M = 4.0         # an old layout this near is the same road
REACH_M = 7.0             # a mapped road this near may be the circuit
SAME_WAY = np.cos(np.radians(35.0))
STREET_BEND = 1 / 80      # 1/m: in sharper bends two streets meet in a point, which is not where the race turns
JUMP_PRICE, FAR_PRICE, STREET_PRICE, NONE_PRICE = 1.0, 0.03, 0.3, 1.5  # of the path through the candidates
SMOOTH_M = 5.0            # one standard deviation: takes the corners out of drawn polylines
WIDTH_SMOOTH_M = 10.0     # one standard deviation; Appendix O lets the width of a new circuit change by 1 m over 20 m [R]
LEAST_SIDE_M = 3.0        # the axis stays this far inside the road, so that a grid slot fits on either side of it [E]


@dataclass(frozen=True)
class Published:
    """A width [R] between two places in m from the line: `width` in all, or `more_right` added to what is there."""
    start: float
    end: float
    source: str
    width: float = 0.0
    more_right: float = 0.0


_BAKU = "formula1.com circuit guide: 7.6 m at turns 8 and 9"
_PARK = "grandprix.com.au, facts about Albert Park circuit changes: widened to the drivers' right for 2022"
_RULE = "FIA Appendix O 7.3: at least 15 m from the grid to the exit of the first corner of a new circuit"
PUBLISHED = {
    "Baku": (Published(2715, 2800, _BAKU, width=7.6),),
    "Melbourne": (Published(340, 420, _PARK, more_right=2.5), Published(1070, 1150, _PARK, more_right=4.0),
                  Published(1850, 1940, _PARK, more_right=7.5), Published(4100, 4165, _PARK, more_right=3.0),
                  Published(4615, 4690, _PARK, more_right=3.5)),
    "YasMarina": (Published(1405, 1510, "speedcafe.com: turn 5 a 20-metre-wide hairpin", width=20.0),),
    "Jeddah": (Published(-250, 480, _RULE, width=15.0),),
    "Miami": (Published(-250, 480, _RULE, width=15.0),),
}


def ways_near(name: str, track) -> list[tuple[dict, np.ndarray, np.ndarray]]:
    """(tags, points every metre, unit directions) of the mapped roads that can be the circuit."""
    found = []
    for tags, points in mapped(name, track):
        kind = tags.get("highway")
        race = kind == "raceway" and "pit" not in (tags.get("name", "") + tags.get("raceway", "")).lower() and tags.get("area") != "yes"
        if not race and (name not in STREETS or kind in (None, "raceway", "footway")):
            continue
        line = dense(points)
        way = np.gradient(line, axis=0)
        found.append((tags, line, way / np.maximum(np.hypot(*way.T), 1e-9)[:, None]))
    return found


def candidates(track, ways) -> list[list[tuple[float, float, int]]]:
    """Per station (m to the left, price, way) of each mapped road that runs along here; way -1 is none."""
    tree, owner = cKDTree(np.vstack([w[1] for w in ways])), np.concatenate([np.full(len(w[1]), k) for k, w in enumerate(ways)])
    points, along = np.vstack([w[1] for w in ways]), np.vstack([w[2] for w in ways])
    bend, out = np.abs(gaussian_filter1d(track.curvature, 3, mode="wrap")), []
    for i, near in enumerate(tree.query_ball_point(track.centre, REACH_M)):
        best = {}
        for k in near:
            race = ways[owner[k]][0]["highway"] == "raceway"
            away = points[k] - track.centre[i]
            if abs(along[k] @ track.tangent[i]) < SAME_WAY or abs(away @ track.tangent[i]) > 1.0 or not race and bend[i] > STREET_BEND:
                continue
            left = float(away @ track.normal[i])
            best[owner[k]] = min(best.get(owner[k], (np.inf, 0, 0)), (abs(left), left, 0.0 if race else STREET_PRICE))
        out.append([(left, FAR_PRICE * size + price, k) for k, (size, left, price) in best.items()] + [(0.0, NONE_PRICE, -1)])
    return out


def followed(options) -> tuple[np.ndarray, np.ndarray]:
    """The cheapest run through the candidates (metres to the left, way), without needless jumps from road to road."""
    cost, back = [np.array([o[1] for o in options[0]])], []
    for before, here in zip(options, options[1:]):
        step = np.array([[JUMP_PRICE * abs(b[0] - a[0]) * (a[2] >= 0 and b[2] >= 0) for a in before] for b in here])
        whole = step + cost[-1]
        back.append(whole.argmin(axis=1))
        cost.append(whole.min(axis=1) + [o[1] for o in here])
    at = [int(cost[-1].argmin())]
    for choice in reversed(back):
        at.append(int(choice[at[-1]]))
    chosen = [o[k] for o, k in zip(options, reversed(at))]
    return np.array([c[0] for c in chosen]), np.array([c[2] for c in chosen])


def bridged(track, values: np.ndarray, known: np.ndarray, smooth_m: float) -> np.ndarray:
    filled = np.interp(track.s, track.s[known], values[known], period=track.length) if known.any() else np.zeros(len(values))
    return gaussian_filter1d(filled, smooth_m * len(values) / track.length, mode="wrap")


def measured_before(name: str, track) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(right, left, known): m from our line to the edges that TUMFTM measured on the older layout."""
    old, _ = old_track(name)
    m, shift = fit_line(old.centre, track.centre, keep=65)
    centre, normal = old.centre @ m.T + shift, old.normal @ (m.T / np.sqrt(np.linalg.det(m)))
    distance, i = cKDTree(centre).query(track.centre)
    left = ((centre[i] - track.centre) * track.normal).sum(1)
    same = (distance < SAME_ROAD_M) & ((normal[i] * track.normal).sum(1) > 0.97)
    return old.w_right[i] - left, old.w_left[i] + left, same


def lane_width(tags: dict, least: float) -> float | None:
    """Width from the tags of a mapped road, None if they say nothing or less than the FIA figure `least`."""
    if tags.get("highway") == "raceway":
        text = tags.get("width", "")
        return float(text) if text.replace(".", "", 1).isdigit() else None
    count = tags.get("lanes", "")
    wide = int(count) * LANE_M - WALLS_TAKE_M if count.isdigit() else 0.0
    return min(wide, MOST_M) if wide >= least else None  # fewer lanes than a race needs: parking and bus lanes are not in the count


def edges(name: str, track) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(right, left, source of the centre, source of the width) per station."""
    usual, ways = float(REBUILT[name][2]), ways_near(name, track)
    off, way = followed(candidates(track, ways)) if ways else (np.zeros(len(track.s)), np.full(len(track.s), -1))
    centre = np.where(way >= 0, "osm", "f1-circuits").astype(object)
    width, source = np.full(len(off), usual), np.full(len(off), "one FIA figure", dtype=object)
    for k in set(way[way >= 0]):
        if (given := lane_width(ways[k][0], usual)) is not None:
            here = way == k
            width[here], source[here] = given, "osm width" if ways[k][0]["highway"] == "raceway" else "osm lanes"
    off, step = bridged(track, off, way >= 0, SMOOTH_M), len(off) / track.length
    right, left = width / 2 - off, width / 2 + off
    if name in MEASURED_BEFORE:
        old_right, old_left, same = measured_before(name, track)
        right, left = np.where(same, old_right, right), np.where(same, old_left, left)
        centre[same], source[same] = "tumftm", "tumftm"
    for p in PUBLISHED.get(name, ()):
        here = (track.s - p.start) % track.length <= p.end - p.start
        if p.width:
            extra = 0.5 * (p.width - right - left)
            right, left = np.where(here, right + extra, right), np.where(here, left + extra, left)
        right = np.where(here, right + p.more_right, right)
        source[here] = p.source
    right, left = (gaussian_filter1d(x, WIDTH_SMOOTH_M * step, mode="wrap") for x in (right, left))
    wide = np.maximum(right + left, 2 * LEAST_SIDE_M)
    left = np.clip(left, LEAST_SIDE_M, wide - LEAST_SIDE_M)
    return wide - left, left, centre, source


MARKS = {"tumftm": "measured", "osm width": "derived", "osm lanes": "derived", "one FIA figure": "estimated"}


def stretches(track, right, left, centre, source) -> list[dict]:
    """Runs with one source each. Marks: measured (survey or satellite), derived (map tags, rules, published figures), estimated."""
    change = np.flatnonzero((centre[1:] != centre[:-1]) | (source[1:] != source[:-1])) + 1
    rows = []
    for a, b in zip([0, *change], [*change, len(centre)]):
        wide = (right + left)[a:b]
        rows.append({"from_m": round(float(track.s[a])), "to_m": round(float(track.s[b] if b < len(track.s) else track.length)),
                     "centre": centre[a], "width": source[a], "mark": MARKS.get(source[a], "derived"),
                     "width_m": [round(float(wide.min()), 1), round(float(wide.max()), 1)]})
    return rows


def build(name: str) -> dict:
    path = OUT / f"{name}.csv"
    table = np.loadtxt(path, delimiter=",", comments="#")
    track = track_of(name, np.column_stack([table[:, :2], np.full((len(table), 2), REBUILT[name][2] / 2)]))
    right, left, centre, source = edges(name, track)
    step = np.hypot(*(np.roll(table[:, :2], -1, axis=0) - table[:, :2]).T)
    at = np.concatenate([[0.0], np.cumsum(step)[:-1]]) * track.length / step.sum()
    table[:, 2], table[:, 3] = (np.interp(at, track.s, x, period=track.length) for x in (right, left))
    with open(path, "w", newline="") as file:
        file.write("# x_m,y_m,w_tr_right_m,w_tr_left_m,z_m,banking_deg\n")
        file.writelines(",".join(f"{v:.6f}" for v in row) + "\n" for row in table)
    rows = stretches(track, right, left, centre, source)
    share = {m: round(float(np.mean([MARKS.get(s, "derived") == m for s in source])), 2) for m in ("measured", "derived", "estimated")}
    wide = right + left
    print(f"{name:10} width {np.percentile(wide, [5, 50, 95]).round(1)} centre moved {np.abs(left - right).mean() / 2:.1f} "
          f"(most {np.abs(left - right).max() / 2:.1f}) m, {share}", flush=True)
    return {"share": share, "stretches": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=CIRCUITS, default=list(CIRCUITS))
    book = OUT / "widths.json"
    about = json.loads(book.read_text()) if book.exists() else {}
    for name in parser.parse_args().only:
        about[name] = build(name)
    book.write_text(json.dumps(dict(sorted(about.items())), indent=1) + "\n")


if __name__ == "__main__":
    main()
