"""Road edges of a circuit from the painted lines in an aerial photo.

    python tools/measure_edges.py Zandvoort --photo zandvoort.tif [--write] [--picture out.png]

--photo: a GeoTIFF with red, green and blue at 0.3 m a pixel or finer, in any grid of metres. Reading it needs `rasterio`, which the
simulator itself does not use. The photo is laid on our road like the height surveys (tools/build_heights.py), then cut into a strip
that runs straight along the road. On both sides the line where asphalt meets paint is followed round the lap (`followed`).
With --write the widths go into data/tracks_v2/<circuit>.csv and the stretches into widths.json; x, y, height and banking stay.
"""
import argparse
import json

import numpy as np
from build_heights import OnMap, map_of
from build_tracks import DATA
from build_widths import LEAST_SIDE_M
from scipy.ndimage import gaussian_filter1d, map_coordinates

from f1sim.track.model import Track

ALONG_M, ACROSS_M = 0.5, 0.1    # size of a cell of the strip
NEAREST_M, FURTHEST_M = 3.0, 13.0  # the edge is looked for this far from the drawn axis
PAINT_M, ROAD_M = 0.3, 0.8      # paint outside of the edge is compared with this much road inside it
LINE_M = 0.15                   # width of the line, which belongs to the road
MOVE_PRICE = 0.6                # of one cell sideways per step, in units of the usual contrast of the line
SURE = 0.45                     # a line is seen where its contrast is this share of the usual one
PULL = 0.10                     # per m away from the edge we have, in the same units: walls and fences run parallel to the road too
GAP_M = 60.0                    # longer holes in a line are not bridged: there the old width stays
SMOOTH_M = 4.0                  # one standard deviation
FIRST = 0.5                     # a line loses this share of the contrast of a line further inside: beyond the edge lie kerbs, pit lane, walls
HIDDEN = {                      # (from, to, side or 0 for both) in m where the photo does not show the edge
    "Miami": ((5270, 250, 0), (3510, 4055, 0)),  # building site at the pits; motorway bridges and their shadow
    "Zandvoort": ((446, 502, -1),),  # the line of the pit exit runs across the road
}
PAINT = {                       # what the edge line looks like, and the credit for the photo
    "Zandvoort": ("white", "aerial photo 2025, Beeldmateriaal Nederland / PDOK, CC BY 4.0"),
    "Miami": ("blue", "aerial photo of 2023-01-11, USGS, The National Map: Orthoimagery, public domain"),
}


def strip(track: Track, photo: str, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(station, m to the left, colour) of the photo along the road."""
    import rasterio
    from rasterio.warp import transform

    with rasterio.open(photo) as file:
        colours, grid, crs = file.read([1, 2, 3]), file.transform, file.crs
    metres = lambda p: np.column_stack(transform("EPSG:4326", crs, *np.asarray(p, dtype=float).T))
    loop, roads = map_of(name)
    on_map = OnMap(track, metres(loop), [metres(r) for r in roads])
    s, lateral = np.arange(0, track.length, ALONG_M), np.arange(FURTHEST_M + 3, -FURTHEST_M - 3.01, -ACROSS_M)
    at = lambda x: np.column_stack([np.interp(s, track.s, x[:, k], period=track.length) for k in (0, 1)])
    spots = on_map((at(track.centre)[:, None] + at(track.normal)[:, None] * lateral[None, :, None]).reshape(-1, 2))
    cells = [(grid.f - spots[:, 1]) / -grid.e - 0.5, (spots[:, 0] - grid.c) / grid.a - 0.5]
    return s, lateral, np.stack([map_coordinates(c, cells, order=1).reshape(len(s), -1) for c in colours], -1).astype(float)


def contrast(colour: np.ndarray, lateral: np.ndarray, side: int, paint: str) -> tuple[np.ndarray, np.ndarray]:
    """(m from the axis, how much a line begins there) on the side (+1 left)."""
    red, green, blue = np.moveaxis(colour, -1, 0)
    level = (red + green + blue) / 3 if paint == "white" else (green + blue) / 2 - red
    out = side * lateral
    order = np.argsort(out)
    out, level = out[order], gaussian_filter1d(level[:, order], 1.0 / ALONG_M, axis=0, mode="wrap")
    total = np.cumsum(np.pad(level, ((0, 0), (1, 0))), axis=1)
    k, beyond, within = np.arange(len(out)), round(PAINT_M / ACROSS_M), round(ROAD_M / ACROSS_M)
    end, start = np.minimum(k + beyond, len(out) - 1), np.maximum(k - within, 0)
    rise = (total[:, end] - total[:, k]) / beyond - (total[:, k] - total[:, start]) / within
    keep = (out >= NEAREST_M) & (out <= FURTHEST_M)
    return out[keep], np.maximum(rise[:, keep], 0.0)


def followed(out: np.ndarray, rise: np.ndarray, near: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(m from the axis, seen) of the line round the lap: the run with the most contrast that moves sideways least and stays near the
    edge we have, `near`."""
    usual = np.median(rise.max(axis=1))
    share = np.minimum(rise / usual, 1.0)
    inside = np.maximum.accumulate(np.pad(share, ((0, 0), (round(ROAD_M / ACROSS_M), 0)))[:, :share.shape[1]], axis=1)
    value = share - FIRST * inside - PULL * np.abs(out[None] - near[:, None])
    turns = np.vstack([value, value])  # twice round, so that the ends meet
    best, back = turns[0], np.zeros(turns.shape, dtype=np.int8)
    for i in range(1, len(turns)):
        moved = np.stack([np.concatenate([np.full(max(m, 0), -np.inf), best[max(-m, 0):len(best) - max(m, 0)], np.full(max(-m, 0), -np.inf)])
                          - MOVE_PRICE * abs(m) for m in range(-3, 4)])
        back[i] = moved.argmax(axis=0) - 3
        best = turns[i] + moved.max(axis=0)
    k, path = int(best.argmax()), np.empty(len(turns), dtype=int)
    for i in range(len(turns) - 1, -1, -1):
        path[i] = k
        k -= back[i][k]
    half = len(value) // 2
    path = np.concatenate([path[len(value):len(value) + half], path[half:len(value)]])
    return out[path], rise[np.arange(len(path)), path] > SURE * usual


def filled(s: np.ndarray, found: np.ndarray, seen: np.ndarray, before: np.ndarray, length: float) -> tuple[np.ndarray, np.ndarray]:
    """(edge, measured): short holes bridged, in long ones the edge from before."""
    known = np.flatnonzero(seen)
    gap = np.zeros(len(s))
    for a, b in zip(known, np.roll(known, -1)):
        inner = np.arange(a + 1, b if b > a else b + len(s)) % len(s)
        gap[inner] = (len(inner) + 1) * ALONG_M
    measured = seen | (gap <= GAP_M)
    bridge = np.interp(s, s[known], found[known], period=length) + LINE_M
    edge = np.where(measured, bridge, before)
    return gaussian_filter1d(edge, SMOOTH_M / ALONG_M, mode="wrap"), measured


def stretches(s, measured, wide, old: list[dict], credit: str, length: float) -> list[dict]:
    """The rows of widths.json: measured ones, and between them what was there."""
    change = np.flatnonzero(measured[1:] != measured[:-1]) + 1
    rows = []
    for a, b in zip([0, *change], [*change, len(s)]):
        start, end = round(float(s[a])), round(float(s[b])) if b < len(s) else round(length)
        if measured[a]:
            rows.append({"from_m": start, "to_m": end, "centre": credit, "width": credit, "mark": "measured",
                         "width_m": [round(float(wide[a:b].min()), 1), round(float(wide[a:b].max()), 1)]})
            continue
        rows += [r | {"from_m": max(start, r["from_m"]), "to_m": min(end, r["to_m"])} for r in old if r["from_m"] < end and r["to_m"] > start]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("circuit", choices=PAINT)
    parser.add_argument("--photo", required=True)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--picture", help="draw the edges on the strip, to check them by eye")
    args = parser.parse_args()
    path = DATA / "tracks_v2" / f"{args.circuit}.csv"
    table = np.loadtxt(path, delimiter=",", comments="#")
    track = Track.from_centreline(args.circuit, table[:, :2], table[:, 2], table[:, 3])
    paint, credit = PAINT[args.circuit]
    s, lateral, colour = strip(track, args.photo, args.circuit)
    edges, sure = [], []
    for side, before in ((-1, track.w_right), (1, track.w_left)):
        before = np.interp(s, track.s, before, period=track.length)
        found, seen = followed(*contrast(colour, lateral, side, paint), before)
        for start, end, where in HIDDEN[args.circuit]:
            seen &= (where == -side) | ((s - start) % track.length > (end - start) % track.length)
        edge, measured = filled(s, found, seen, before, track.length)
        edges.append(np.maximum(edge, LEAST_SIDE_M))
        sure.append(measured)
    (right, left), measured = edges, sure[0] & sure[1]
    wide = right + left
    was = np.interp(s, track.s, track.w_left + track.w_right, period=track.length)
    print(f"{args.circuit}: both edges measured on {measured.mean():.0%} of the lap (right {sure[0].mean():.0%}, left {sure[1].mean():.0%}); "
          f"width 5/50/95% {np.percentile(wide, [5, 50, 95]).round(1)} m, was {np.percentile(was, [5, 50, 95]).round(1)}")
    if args.picture:
        draw(args.picture, colour, lateral, right, left, measured)
    if args.write:
        step = np.hypot(*(np.roll(table[:, :2], -1, axis=0) - table[:, :2]).T)
        at = np.concatenate([[0.0], np.cumsum(step)[:-1]]) * track.length / step.sum()
        table[:, 2], table[:, 3] = (np.interp(at, s, x, period=track.length) for x in (right, left))
        with open(path, "w", newline="") as file:
            file.write("# x_m,y_m,w_tr_right_m,w_tr_left_m,z_m,banking_deg\n")
            file.writelines(",".join(f"{v:.6f}" for v in row) + "\n" for row in table)
        book = DATA / "tracks_v2" / "widths.json"
        about = json.loads(book.read_text())
        rows = stretches(s, measured, wide, about[args.circuit]["stretches"], credit, track.length)
        share = {m: round(sum(r["to_m"] - r["from_m"] for r in rows if r["mark"] == m) / track.length, 2) for m in ("measured", "derived", "estimated")}
        about[args.circuit] = {"share": share, "stretches": rows}
        book.write_text(json.dumps(about, indent=1) + "\n")


def draw(path: str, colour, lateral, right, left, measured) -> None:
    from PIL import Image

    view = colour.transpose(1, 0, 2).astype(np.uint8)
    along = np.arange(view.shape[1])
    for edge in (-right, left):
        view[((lateral[0] - edge) / ACROSS_M).round().astype(int), along] = np.where(measured[:, None], [255, 0, 0], [255, 200, 0])
    wide = 1450
    rows = [np.pad(view[:, i:i + wide], ((0, 6), (0, wide - len(along[i:i + wide])), (0, 0)), constant_values=255) for i in along[::wide]]
    Image.fromarray(np.vstack(rows)).save(path)


if __name__ == "__main__":
    main()
