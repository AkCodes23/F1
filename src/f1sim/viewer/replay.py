"""Every car's state at every step, as one packed record: the format of replay files and of the live stream.

Needs numpy only and knows no viewer, so a replay can be played by any of them or studied on its own:

    replay = Replay("out/race.f1replay")
    replay.channel("speed")[:, 3]     # m/s of car 3 at every step
    replay.channel("x")               # (steps, cars)

Axes are the simulator's: metres, x and y on the ground, height up, angles in radians. Heading is anticlockwise
from +x, pitch + nose up, roll + left side up, steer + left.

File: FILE_HEADER, then the description of the cars as JSON, then records of one fixed size. A step is found
without an index, and a file cut short by a crash loses its last record at most.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

VERSION = 1
PACKET_MAGIC, FILE_MAGIC = b"F1GV", b"F1RP"
STATE, META = 1, 2            # kinds of packet
UNKNOWN = 255                 # compound or gear this car model does not have
DRS, OFF_TRACK, OUT, FINISHED = 1, 2, 4, 8   # bits of `flags`
FLUSH_EVERY = 100             # records: after a crash at most 5 s are missing
SUFFIX = ".f1replay"

# Fixed-offset binary layout for replay files and packet framing.
HEADER = np.dtype([("magic", "S4"), ("version", "<u2"), ("kind", "u1"), ("spare", "u1"), ("frame", "<u4"),
                   ("cars", "<u2"), ("spare2", "<u2"), ("time", "<f8"), ("rate", "<f4")])
CAR = np.dtype([(name, "<f4") for name in (
    "x", "y", "height", "heading", "pitch", "roll",
    "steer",                          # rad at the road wheels
    "speed",                          # m/s
    "throttle", "brake",              # 0..1
    "distance",                       # m along the lap
    "gap_leader", "gap_ahead",        # s, NaN while unknown
    "lap_time", "last_lap", "best_lap")] + [   # s, NaN while there is none
    ("gear", "u1"), ("compound", "u1"), ("flags", "u1"),
    ("position", "u1"),               # 1 = leader, 0 = not in the race
    ("lap", "<u2"),                   # being driven, from 1
    ("spawns", "<u2"),                # changes when a car is put somewhere else: do not draw it gliding there
    ("tyre_laps", "<u2"), ("spare", "<u2")])
FILE_HEADER = np.dtype([("magic", "S4"), ("version", "<u2"), ("cars", "<u2"), ("meta_bytes", "<u4"), ("dt", "<f4")])


class Frame(NamedTuple):
    frame: int
    time: float       # s of simulated time since the recording began
    rate: float       # playback speed at which the simulator ran
    cars: np.ndarray  # dtype CAR


def record_type(n_cars: int) -> np.dtype:
    return np.dtype([("head", HEADER), ("cars", CAR, (n_cars,))])


def _head(kind: int, n_cars: int, frame: int = 0, time: float = 0.0, rate: float = 1.0) -> np.ndarray:
    return np.array((PACKET_MAGIC, VERSION, kind, 0, frame, n_cars, 0, time, rate), dtype=HEADER)


def pack_state(frame: Frame) -> bytes:
    return _head(STATE, len(frame.cars), *frame[:3]).tobytes() + frame.cars.tobytes()


def pack_meta(meta: dict) -> bytes:
    """What does not change from step to step: circuit, car size, names, teams and colours."""
    return _head(META, len(meta["cars"])).tobytes() + json.dumps(meta).encode()


def unpack(packet: bytes) -> Frame | dict:
    """The Frame or the description in a packet. ValueError if it is neither, or of another version."""
    if len(packet) < HEADER.itemsize:
        raise ValueError("packet is too short")
    head = np.frombuffer(packet, HEADER, 1)[0]
    if head["magic"] != PACKET_MAGIC:
        raise ValueError("not an F1 simulator packet")
    if head["version"] != VERSION:
        raise ValueError(f"packet version {head['version']}, this program reads {VERSION}")
    body = packet[HEADER.itemsize:]
    if head["kind"] == META:
        return json.loads(body)
    if head["kind"] != STATE or len(body) != head["cars"] * CAR.itemsize:
        raise ValueError("damaged packet")
    return Frame(int(head["frame"]), float(head["time"]), float(head["rate"]), np.frombuffer(body, CAR))


class Recorder:
    """Appends steps to a new file. Never overwrites: if the name is taken, it adds a number."""

    def __init__(self, path: Path, meta: dict, dt: float):
        self.path = _free(Path(path))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cars, self._written = len(meta["cars"]), 0
        text = json.dumps(meta).encode()
        self._file = open(self.path, "xb")
        self._file.write(np.array((FILE_MAGIC, VERSION, self._cars, len(text), dt), dtype=FILE_HEADER).tobytes() + text)

    def append(self, frame: Frame) -> None:
        if len(frame.cars) != self._cars:
            raise ValueError(f"this recording has {self._cars} cars, not {len(frame.cars)}")
        self._file.write(pack_state(frame))
        self._written += 1
        if self._written % FLUSH_EVERY == 0:
            self._file.flush()

    def close(self) -> None:
        self._file.close()


def _free(path: Path) -> Path:
    path = path if path.suffix else path.with_suffix(SUFFIX)
    tries = [path] + [path.with_stem(f"{path.stem}-{k}") for k in range(2, 1000)]
    return next(p for p in tries if not p.exists())


class Replay:
    """A recorded file. Steps stay on disk until they are asked for, so long races cost no memory."""

    def __init__(self, path: Path):
        path = Path(path)
        with open(path, "rb") as file:
            raw = file.read(FILE_HEADER.itemsize)
            if len(raw) < FILE_HEADER.itemsize or raw[:4] != FILE_MAGIC:
                raise ValueError(f"{path} is not a replay")
            head = np.frombuffer(raw, FILE_HEADER)[0]
            if head["version"] != VERSION:
                raise ValueError(f"{path} has version {head['version']}, this program reads {VERSION}")
            self.meta: dict = json.loads(file.read(int(head["meta_bytes"])))
        self.dt = float(head["dt"])
        kind, start = record_type(int(head["cars"])), FILE_HEADER.itemsize + int(head["meta_bytes"])
        count = (path.stat().st_size - start) // kind.itemsize
        self.records = np.memmap(path, kind, "r", start, (count,)) if count else np.zeros(0, kind)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def duration(self) -> float:
        return max(len(self) - 1, 0) * self.dt

    def index(self, seconds: float) -> int:
        """Step drawn at this moment of the replay, kept inside the file."""
        return int(np.clip(round(seconds / self.dt), 0, max(len(self) - 1, 0)))

    def packet(self, k: int) -> bytes:
        return self.records[k].tobytes()

    def channel(self, name: str) -> np.ndarray:
        """(steps, cars) values of one field of CAR."""
        return np.asarray(self.records["cars"][name])


class ReplayWriter:
    """Records a Session or Race to `.f1replay` files. Rotates to a new file if `source.sim` changes."""

    def __init__(self, source, record: Path):
        self.source, self._record = source, Path(record)
        self.recorder: Recorder | None = None
        self._open()

    def _open(self) -> None:
        from .capture import Capture

        self._close_recorder()
        self._capture = Capture(self.source)
        self.recorder = Recorder(self._record, self._capture.meta(), self._capture.sim.dt)

    def after_step(self, rate: float = 1.0) -> None:
        if self.source.sim is not self._capture.sim:
            self._open()
        frame = self._capture.frame(rate)._replace(rate=1.0)
        if self.recorder:
            try:
                self.recorder.append(frame)
            except OSError as problem:  # a full disk must not end the simulation
                print(f"recording stopped, {self.recorder.path} is incomplete: {problem}", flush=True)
                self._close_recorder()

    def _close_recorder(self) -> None:
        recorder, self.recorder = self.recorder, None
        if recorder:
            try:
                recorder.close()
            except OSError as problem:
                print(f"could not finish {recorder.path}: {problem}", flush=True)

    def close(self) -> None:
        self._close_recorder()
