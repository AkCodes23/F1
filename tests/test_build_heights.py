"""tools/build_heights.py on made-up ground whose height and banking are known, and tools/raster.py on files written here."""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from f1sim.track.catalog_v2 import load_track_v2
from f1sim.track.model import Track

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_heights as heights  # noqa: E402
import raster  # noqa: E402

EAST, NORTH = 630000.0, 3339000.0   # corner of the made-up survey
RADIUS, TILT = 120.0, 8.0           # an oval banked to the inside: in a left-hand bend the right edge is higher


def oval() -> Track:
    angle = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    points = RADIUS * np.column_stack([1.4 * np.cos(angle), np.sin(angle)])
    return Track.from_centreline("oval", points, np.full(300, 6.0), np.full(300, 6.0))


def ground(track: Track, size: int = 512) -> np.ndarray:
    """1 m cells, row 0 in the north: a slope of 2% to the east, and the road tilted about its own middle."""
    from scipy.spatial import cKDTree
    column, row = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    points = np.column_stack([column.ravel() - size / 2, size / 2 - row.ravel()])
    i = cKDTree(track.centre).query(points)[1]
    left = ((points - track.centre[i]) * track.normal[i]).sum(1)
    z = 100 + 0.02 * track.centre[i][:, 0] - np.tan(np.radians(TILT)) * np.clip(left, -9, 9)
    return (z + np.random.default_rng(1).normal(0, 0.03, len(z))).reshape(size, size)


class Survey:
    def __init__(self, cells):
        self.cells = cells

    def window(self, *box):
        return self.cells, EAST + 0.5, NORTH - 0.5, 1.0


def on_map(track):
    """The survey's axes are turned by 30 degrees against the road's in `loop`, so the fit has to find that."""
    return heights.OnMap(track, track.centre[::7] + [EAST + 256, NORTH - 256], [track.centre + [EAST + 256, NORTH - 256]])


def test_height_and_banking_are_found_on_made_up_ground():
    track = oval()

    height, bank, good = heights.cleaned(track, *heights.surveyed(track, Survey(ground(track)), on_map(track)))

    assert good.mean() > 0.99
    assert bank == pytest.approx(np.full(len(bank), -TILT), abs=0.5)
    assert height == pytest.approx(100 + 0.02 * track.centre[:, 0], abs=0.15)


def test_a_bridge_is_left_out_and_bridged_over():
    track, cells = oval(), None
    cells = ground(track)
    cells[250:262, 380:] += 6.0  # something high across the road in the east
    height, bank, good = heights.cleaned(track, *heights.surveyed(track, Survey(cells), on_map(track)))
    assert 0.8 < good.mean() < 0.99
    assert height == pytest.approx(100 + 0.02 * track.centre[:, 0], abs=0.3)


def test_the_wrong_place_is_refused():
    track = oval()
    with pytest.raises(ValueError, match="wrong place"):
        heights.cleaned(track, *heights.surveyed(track, Survey(np.full((512, 512), np.nan)), on_map(track)))


def test_utm_agrees_with_a_published_example():
    """Snyder, Map Projections (1987), page 269: 40 30' N 73 30' W is 627106.5 E 4484124.4 N, on the ellipsoid of Clarke 1866.

    On WGS84 the same place is 627103 E 4484334 N."""
    east, north = heights.utm(np.array([[-73.5, 40.5]]))[0]
    assert (east, north) == (pytest.approx(627103.1, abs=1), pytest.approx(4484334, abs=2))


def test_only_what_exceeds_the_usual_fall_of_a_road_is_kept():
    assert heights.beyond_usual(np.array([-4.29, -1.0, 0.0, 1.2, 2.29])) == pytest.approx([-3.0, 0, 0, 0, 1.0], abs=0.01)


def test_the_heights_of_austin_are_those_of_the_survey():
    """Published: 30.9 m between the lowest and the highest point (formula1.com). The car's own log gave 30.0."""
    table = np.loadtxt(heights.DATA / "tracks_v2" / "Austin.csv", delimiter=",", comments="#")
    assert np.ptp(table[:, 4]) == pytest.approx(30.9, abs=0.3)


# ------------------------------------------------------------------ files

def lzw(data: bytes) -> bytes:
    """A plain TIFF LZW writer, to test the reader against."""
    table, bits, out, held, count = {bytes([i]): i for i in range(256)}, 9, bytearray(), 0, 0
    following, word = 258, b""

    def put(code):
        nonlocal held, count
        held, count = (held << bits) | code, count + bits
        while count >= 8:
            count -= 8
            out.append((held >> count) & 255)
        held &= (1 << count) - 1

    put(256)
    for byte in data:
        longer = word + bytes([byte])
        if longer in table:
            word = longer
            continue
        put(table[word])
        table[longer], following, word = following, following + 1, bytes([byte])
        if following == (1 << bits) and bits < 12:
            bits += 1
        elif following == 4094:
            put(256)
            table, bits, following = {bytes([i]): i for i in range(256)}, 9, 258
    put(table[word])
    put(257)
    if count:
        out.append((held << (8 - count)) & 255)
    return bytes(out)


def write_tiff(path, cells, packing, predictor, tile=64):
    rows, columns = cells.shape
    blocks = []
    for r in range(0, rows, tile):
        for c in range(0, columns, tile):
            block = np.zeros((tile, tile), "<f4")
            part = cells[r:r + tile, c:c + tile]
            block[:part.shape[0], :part.shape[1]] = part
            raw = block.tobytes()
            if predictor == 3:
                planes = block.astype(">f4").view(np.uint8).reshape(tile, tile, 4).transpose(0, 2, 1).reshape(tile, -1)
                raw = np.diff(planes, axis=1, prepend=np.uint8(0)).astype(np.uint8).tobytes()
            blocks.append({1: bytes, 5: lzw, 8: zlib.compress}[packing](raw))
    entries = [(256, 3, [columns]), (257, 3, [rows]), (258, 3, [32]), (259, 3, [packing]), (277, 3, [1]), (317, 3, [predictor]),
               (322, 3, [tile]), (323, 3, [tile]), (324, 4, None), (325, 4, [len(b) for b in blocks]), (339, 3, [3]),
               (33550, 12, [1.0, 1.0, 0.0]), (33922, 12, [0.0, 0.0, 0.0, EAST, NORTH, 0.0])]
    sizes = {3: "H", 4: "I", 12: "d"}
    extra = 8 + 2 + 12 * len(entries) + 4
    length = lambda kind, n: struct.calcsize("<" + sizes[kind] * n)
    first = extra + sum(length(k, len(v or blocks)) for _, k, v in entries if length(k, len(v or blocks)) > 4)
    entries[8] = (324, 4, list(first + np.cumsum([0, *map(len, blocks[:-1])])))
    head, more = struct.pack("<2sHIH", b"II", 42, 8, len(entries)), b""
    for tag, kind, values in entries:
        raw = struct.pack("<" + sizes[kind] * len(values), *(v if kind == 12 else int(v) for v in values))
        if len(raw) > 4:
            place, more = struct.pack("<I", extra + len(more)), more + raw
        else:
            place = raw.ljust(4, b"\0")
        head += struct.pack("<HHI", tag, kind, len(values)) + place
    path.write_bytes(head + b"\0\0\0\0" + more + b"".join(blocks))


@pytest.mark.parametrize("packing, predictor", [(1, 1), (5, 1), (5, 3), (8, 3)])
def test_a_window_of_a_tiff_is_read_right(tmp_path, packing, predictor):
    cells = np.round(np.random.default_rng(2).normal(50, 9, (150, 200)), 2).astype(np.float32)
    write_tiff(tmp_path / "a.tif", cells, packing, predictor)
    part, west, north, size = raster.open_raster(tmp_path / "a.tif").window(EAST + 60.2, NORTH - 130.5, EAST + 140.7, NORTH - 20.1)
    assert (west, north, size) == (EAST + 60.5, NORTH - 20.5, 1.0)
    assert np.array_equal(part, cells[20:131, 60:141].astype(float))
    with pytest.raises(ValueError, match="does not cover"):
        raster.open_raster(tmp_path / "a.tif").window(0, 0, 10, 10)


def test_an_ascii_grid_is_read_right(tmp_path):
    cells = np.arange(12.0).reshape(3, 4)
    head = f"ncols 4\nnrows 3\nxllcorner {EAST}\nyllcorner {NORTH}\ncellsize 2\nnodata_value 5\n"
    (tmp_path / "a.asc").write_text(head + "\n".join(" ".join(map(str, row)) for row in cells))
    part, west, north, size = raster.open_raster(tmp_path / "a.asc").window(0, 0, 1, 1)
    assert (west, north, size) == (EAST + 1, NORTH + 5, 2) and np.isnan(part[1, 1]) and part[2, 3] == 11


def test_other_files_are_refused(tmp_path):
    (tmp_path / "a.tif").write_bytes(b"not a picture at all")
    with pytest.raises(ValueError, match="not a classic TIFF"):
        raster.open_raster(tmp_path / "a.tif")


def test_the_dutch_grid_puts_known_points_where_they_belong():
    """The tower of Amersfoort is the origin; Westertoren, Amsterdam: 120,700.7 and 487,525.5 m (Schreutelkamp and Strang van Hees)."""
    found = heights.dutch(np.array([[5.38720621, 52.15517440], [4.88352559, 52.37453253]]))
    assert found == pytest.approx(np.array([[155000.0, 463000.0], [120700.723, 487525.501]]), abs=0.6)
