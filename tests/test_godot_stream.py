"""Sending to a viewer that may not be there, and the byte offsets the Godot scripts rely on."""
import json
import re
import socket
import time
from pathlib import Path

import numpy as np
import pytest

from f1sim.viewer import godot_stream, replay
from f1sim.viewer.godot_stream import Broadcast, UdpSender, play
from f1sim.viewer.session import HumanSession

SCRIPTS = Path(__file__).parents[1] / "godot" / "scripts"


class Kept:
    """Stands in for the socket."""

    def __init__(self):
        self.packets = []

    def send(self, packet):
        self.packets.append(replay.unpack(packet))
        return True

    def close(self):
        pass

    @property
    def frames(self):
        return [p for p in self.packets if isinstance(p, replay.Frame)]


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def constant(script, name):
    text = (SCRIPTS / script).read_text(encoding="utf-8")
    return json.loads(re.search(rf"^const {name}: \w+ = (.+?)(?:\s+#.*)?$", text, re.MULTILINE).group(1))


def test_godot_reads_every_field_where_python_writes_it():
    for name, dtype in (("HEAD", replay.HEADER), ("CAR", replay.CAR)):
        offsets = {field: dtype.fields[field][1] for field in dtype.names if not field.startswith("spare")}
        assert constant("packet.gd", name) == offsets
    assert constant("packet.gd", "HEADER_BYTES") == replay.HEADER.itemsize
    assert constant("packet.gd", "CAR_BYTES") == replay.CAR.itemsize
    for name in ("VERSION", "STATE", "META", "UNKNOWN", "DRS", "OFF_TRACK", "OUT", "FINISHED"):
        assert constant("packet.gd", name) == getattr(replay, name)


def test_godot_reads_the_replay_header_where_python_writes_it():
    assert constant("replay_source.gd", "FILE_HEADER_BYTES") == replay.FILE_HEADER.itemsize
    assert constant("replay_source.gd", "FILE_VERSION") == replay.VERSION
    assert [replay.FILE_HEADER.fields[f][1] for f in ("version", "cars", "meta_bytes", "dt")] == [4, 6, 8, 12]
    assert constant("main.gd", "PORT") == godot_stream.PORT


def test_packets_arrive_over_the_local_network():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as viewer:
        viewer.bind((godot_stream.HOST, 0))
        viewer.settimeout(2.0)
        sender = UdpSender(viewer.getsockname()[1])
        frame = replay.Frame(3, 0.15, 1.0, np.zeros(22, replay.CAR))
        assert sender.send(replay.pack_state(frame))
        assert replay.unpack(viewer.recv(65536)).frame == 3
        sender.close()


def test_sending_to_nobody_neither_fails_nor_waits():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as taken:  # a port that is certainly free afterwards
        taken.bind((godot_stream.HOST, 0))
        port = taken.getsockname()[1]
    sender, packet = UdpSender(port), bytes(1700)
    began = time.perf_counter()
    for _ in range(2000):
        sender.send(packet)
    assert time.perf_counter() - began < 1.0  # 0.5 ms each would already be far more than it takes
    sender.close()


def test_a_socket_error_is_only_counted():
    class Broken:
        def sendto(self, *_):
            raise ConnectionResetError

    sender = UdpSender()
    sender.close()
    sender._socket = Broken()
    assert not sender.send(b"x") and sender.lost == 1


def test_fast_playback_is_thinned_and_the_description_repeated():
    session, sender, clock = HumanSession("Spielberg"), Kept(), Clock()
    broadcast = Broadcast(session, sender, clock=clock)
    for _ in range(640):  # 2 s at 16 times the normal speed
        session.step({"throttle"})
        broadcast.after_step(rate=16.0)
        clock.now += 0.05 / 16
    assert 60 <= len(sender.frames) <= 81
    assert len(sender.packets) - len(sender.frames) in (2, 3)
    assert sender.frames[-1].rate == 16.0


def test_at_normal_speed_every_step_is_sent_and_recorded(tmp_path):
    session, sender, clock = HumanSession("Spielberg"), Kept(), Clock()
    broadcast = Broadcast(session, sender, tmp_path / "drive", clock=clock)
    for _ in range(50):
        session.step({"throttle"})
        broadcast.after_step()
        clock.now += 0.05
    broadcast.close()
    assert [f.frame for f in sender.frames] == list(range(50))
    assert len(replay.Replay(tmp_path / "drive.f1replay")) == 50


def test_another_circuit_starts_another_recording(tmp_path):
    session = HumanSession("Spielberg")
    broadcast = Broadcast(session, record=tmp_path / "drive.f1replay")
    for track in (None, "Monza"):
        if track:
            session.change_track(track)
        session.step(set())
        broadcast.after_step()
    broadcast.close()
    tracks = [replay.Replay(tmp_path / f"{name}.f1replay").meta["track"] for name in ("drive", "drive-2")]
    assert tracks == ["Spielberg", "Monza"]


def test_a_full_disk_stops_the_recording_and_not_the_simulation(tmp_path, monkeypatch):
    session = HumanSession("Spielberg")
    broadcast = Broadcast(session, record=tmp_path / "drive.f1replay")

    def full(_):
        raise OSError("no space left")

    monkeypatch.setattr(broadcast.recorder, "append", full)
    session.step(set())
    broadcast.after_step()
    broadcast.after_step()
    assert broadcast.recorder is None


@pytest.mark.parametrize("speed, seconds", [(1.0, 5.0), (4.0, 1.25)])
def test_a_replay_is_played_at_the_chosen_speed(tmp_path, speed, seconds):
    recorder = replay.Recorder(tmp_path / "r", {"cars": [{}]}, 0.05)
    for k in range(101):
        recorder.append(replay.Frame(k, k * 0.05, 1.0, np.zeros(1, replay.CAR)))
    recorder.close()
    sender, clock = Kept(), Clock()
    play(replay.Replay(recorder.path), sender, speed, clock=clock, sleep=clock.sleep)
    assert clock.now == pytest.approx(seconds, abs=0.1)
    assert sender.frames[-1].frame == 100 and all(f.rate == speed for f in sender.frames)
    assert not isinstance(sender.packets[0], replay.Frame)  # the description comes first
