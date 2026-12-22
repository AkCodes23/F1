"""Read a window of a height raster: a tiled or striped GeoTIFF (file or https address, only the tiles needed are read) or an ESRI .asc.

Only what public 1 m terrain models use: one band, 32-bit floats or integers, no compression, LZW or deflate, predictors 1 to 3.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from numba import njit

WIDTH, HEIGHT, BITS, PACKING, STRIPS, ROWS, STRIP_SIZES, PREDICTOR = 256, 257, 258, 259, 273, 278, 279, 317
TILE_WIDTH, TILE_HEIGHT, TILES, TILE_SIZES, SAMPLE, SCALE, TIE, NOTHING = 322, 323, 324, 325, 339, 33550, 33922, 42113
FORMATS = {1: "B", 2: "s", 3: "H", 4: "I", 5: "II", 11: "f", 12: "d", 16: "Q"}


class Raster:
    """`window(x0, y0, x1, y1)` gives (heights, x of the first column, y of the first row, metres per cell); row 0 is north."""

    def __init__(self, source: str | Path):
        self.source = str(source)
        self._file = None if self.source.startswith("https://") else open(self.source, "rb")
        head = self._read(0, 65536)
        if head[:4] not in (b"II*\0", b"MM\0*"):
            raise ValueError(f"{source} is not a classic TIFF")
        self.order = "<" if head[:2] == b"II" else ">"
        start = struct.unpack(self.order + "I", head[4:8])[0]
        self.tags = self._tags(start)
        one = lambda tag, usual=None: self.tags.get(tag, (usual,))[0]
        if one(277, 1) != 1 or one(PACKING, 1) not in (1, 5, 8, 32946):
            raise ValueError("only one band, uncompressed, LZW or deflate")
        self.width, self.height, self.packing, self.predictor = one(WIDTH), one(HEIGHT), one(PACKING, 1), one(PREDICTOR, 1)
        kind = {1: "u", 2: "i", 3: "f"}[one(SAMPLE, 1)]
        self.dtype = np.dtype(f"{self.order}{kind}{one(BITS) // 8}")
        self.tiled = TILES in self.tags
        self.block = (one(TILE_WIDTH), one(TILE_HEIGHT)) if self.tiled else (self.width, one(ROWS, self.height))
        self.cell, tie = float(one(SCALE)), self.tags[TIE]
        self.west, self.north = tie[3] - tie[0] * self.cell, tie[4] + tie[1] * self.cell
        self.nothing = float(self.tags[NOTHING][0].split(b"\0")[0]) if NOTHING in self.tags else np.nan

    def _read(self, start: int, size: int) -> bytes:
        if self._file:
            self._file.seek(start)
            return self._file.read(size)
        with urlopen(Request(self.source, headers={"Range": f"bytes={start}-{start + size - 1}"}), timeout=120) as reply:
            if reply.status != 206:
                raise ValueError(f"{self.source} cannot be read in parts")
            return reply.read()

    def _tags(self, start: int) -> dict[int, tuple]:
        count, found = struct.unpack(self.order + "H", self._read(start, 2))[0], {}
        table = self._read(start + 2, 12 * count)
        for i in range(count):
            tag, kind, n = struct.unpack(self.order + "HHI", table[12 * i:12 * i + 8])
            if kind not in FORMATS:
                continue
            size = struct.calcsize(self.order + FORMATS[kind]) * n
            raw = table[12 * i + 8:12 * i + 12]
            raw = raw[:size] if size <= 4 else self._read(struct.unpack(self.order + "I", raw)[0], size)
            found[tag] = (raw,) if kind == 2 else struct.unpack(self.order + FORMATS[kind] * n, raw)
        return found

    def _block(self, column: int, row: int) -> np.ndarray:
        wide, high = self.block
        across = -(-self.width // wide)
        i = row * across + column
        starts, sizes = (self.tags[t] for t in ((TILES, TILE_SIZES) if self.tiled else (STRIPS, STRIP_SIZES)))
        rows = high if self.tiled else min(high, self.height - row * high)
        if sizes[i] == 0:
            return np.full((rows, wide), np.nan)
        raw, size = self._read(starts[i], sizes[i]), wide * rows * self.dtype.itemsize
        if self.packing == 5:
            raw = unpack_lzw(np.frombuffer(raw, np.uint8), size).tobytes()
        elif self.packing != 1:
            raw = zlib.decompress(raw)
        return self._predicted(np.frombuffer(raw[:size], np.uint8), rows, wide)

    def _predicted(self, raw: np.ndarray, rows: int, wide: int) -> np.ndarray:
        if self.predictor == 3:  # differences between bytes, highest bytes of a row first
            planes = np.cumsum(raw.reshape(rows, -1), axis=1, dtype=np.uint8).reshape(rows, self.dtype.itemsize, wide)
            return planes.transpose(0, 2, 1).copy().view(self.dtype.newbyteorder(">"))[..., 0].astype(float)
        values = raw.view(self.dtype).reshape(rows, wide)
        if self.predictor == 2:
            values = np.cumsum(values, axis=1, dtype=self.dtype.newbyteorder("="))
        return values.astype(float)

    def window(self, x0: float, y0: float, x1: float, y1: float) -> tuple[np.ndarray, float, float, float]:
        wide, high = self.block
        first = max(int((x0 - self.west) / self.cell), 0), max(int((self.north - y1) / self.cell), 0)
        last = min(int((x1 - self.west) / self.cell), self.width - 1), min(int((self.north - y0) / self.cell), self.height - 1)
        if last[0] < first[0] or last[1] < first[1]:
            raise ValueError(f"{self.source} does not cover this place")
        columns, rows = (range(first[k] // size, last[k] // size + 1) for k, size in enumerate((wide, high)))
        whole = np.vstack([np.hstack([self._block(c, r) for c in columns]) for r in rows])
        out = whole[first[1] - rows[0] * high:last[1] - rows[0] * high + 1, first[0] - columns[0] * wide:last[0] - columns[0] * wide + 1]
        out = np.where((out == self.nothing) | (out < -1000), np.nan, out)
        return out, self.west + (first[0] + 0.5) * self.cell, self.north - (first[1] + 0.5) * self.cell, self.cell


class AsciiGrid:
    """ESRI .asc with the same `window`."""

    def __init__(self, source: str | Path):
        with open(source, encoding="ascii") as file:
            head = {}
            for _ in range(6):
                place = file.tell()
                words = file.readline().split()
                if len(words) != 2 or not words[0][0].isalpha():
                    file.seek(place)
                    break
                head[words[0].lower()] = float(words[1])
            values = np.loadtxt(file, ndmin=2)
        if values.shape != (int(head["nrows"]), int(head["ncols"])):
            raise ValueError(f"{source}: the table does not have the size its head names")
        self.values = np.where(values == head.get("nodata_value", np.nan), np.nan, values)
        self.cell = head["cellsize"]
        half = 0.0 if "xllcenter" in head else 0.5 * self.cell
        self.west = head.get("xllcenter", head.get("xllcorner", 0.0)) + half
        self.north = head.get("yllcenter", head.get("yllcorner", 0.0)) + half + (values.shape[0] - 1) * self.cell

    def window(self, x0, y0, x1, y1):
        return self.values, self.west, self.north, self.cell


def open_raster(source: str | Path):
    return AsciiGrid(source) if str(source).lower().endswith(".asc") else Raster(source)


@njit(cache=True)
def unpack_lzw(data, size):
    """TIFF's LZW: codes of 9 to 12 bits, highest bit first, 256 clears the table, 257 ends."""
    out = np.zeros(size, np.uint8)
    where, length = np.zeros(4097, np.int64), np.zeros(4097, np.int64)  # each entry is a stretch of `out`
    done, bits, held, bit_count, following, before = 0, 9, 0, 0, 258, -1
    for byte in data:
        held, bit_count = (held << 8) | int(byte), bit_count + 8
        if bit_count < bits:
            continue
        bit_count -= bits
        code = held >> bit_count
        held &= (1 << bit_count) - 1
        if code == 257 or done >= size:
            break
        if code == 256:
            bits, following, before = 9, 258, -1
            continue
        start = done
        if code < 256:
            out[done] = code
            done += 1
        else:
            source, count = where[code], length[code]
            if code >= following:  # not in the table yet: the last string and its own first byte
                source, count = before, start - before + 1
            for k in range(min(count, size - done)):
                out[done + k] = out[source + k]
            done += count
        if before >= 0 and following < 4097:
            where[following], length[following] = before, start - before + 1
            following += 1
        before = start
        if following >= (1 << bits) - 1 and bits < 12:
            bits += 1
    return out
