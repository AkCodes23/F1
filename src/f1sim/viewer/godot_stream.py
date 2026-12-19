"""Shows a running simulation, or a replay of one, in another program on this computer.

Packets (see replay.py) go out over UDP to 127.0.0.1 and nobody has to be listening. The viewer in godot/ is
one listener; any other can use the same packets.

    python -m f1sim.viewer.godot_stream race Spielberg --laps 3 --record out/race.f1replay
    python -m f1sim.viewer.godot_stream play out/race.f1replay --speed 2
    python -m f1sim.viewer.godot_stream info out/race.f1replay
"""
from __future__ import annotations

import argparse
import socket
import time
from pathlib import Path

import numpy as np

from .replay import FINISHED, OUT, Recorder, Replay, pack_meta, pack_state

HOST, PORT = "127.0.0.1", 47820   # never another address: the packets are not protected
STATE_GAP_S = 0.025               # at normal speed every step (20 a second) passes; fast playback is thinned to this
META_GAP_S = 1.0                  # repeated, because the viewer may start later
POLL_S = 0.005


class UdpSender:
    """Sends and forgets. A missing or busy viewer costs a lost packet, never a wait."""

    def __init__(self, port: int = PORT):
        self._to = (HOST, port)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setblocking(False)
        self.lost = 0

    def send(self, packet: bytes) -> bool:
        try:
            self._socket.sendto(packet, self._to)
        except OSError:  # buffer full, or Windows reporting that nobody listens
            self.lost += 1
            return False
        return True

    def close(self) -> None:
        self._socket.close()


class _Throttle:
    """Lets packets through at a limited rate of real time, with the description of the cars once a second."""

    def __init__(self, sender, clock):
        self._sender, self._clock = sender, clock
        self._state_due = self._meta_due = -np.inf

    def send(self, state, meta) -> None:
        """`state` and `meta` make their packet only if it is wanted."""
        now = self._clock()
        if now >= self._meta_due:
            self._meta_due = now + META_GAP_S
            self._sender.send(meta())
        if now >= self._state_due:
            self._state_due = now + STATE_GAP_S
            self._sender.send(state())

    def renew(self) -> None:
        self._state_due = self._meta_due = -np.inf


class Broadcast:
    """Streams and records a Session or Race. Call `after_step` after each of its steps.

    `record`: file for the replay; a change of circuit or of the field of cars starts another one.
    `circuits`: folder of exported circuits; one that is missing is exported when it is first driven.
    """

    def __init__(self, source, sender=None, record: Path | None = None, circuits: Path | None = None,
                 clock=time.perf_counter):
        self.source, self._record, self._circuits = source, record, circuits
        self._sender = sender
        self._throttle = _Throttle(sender, clock) if sender else None
        self.recorder: Recorder | None = None
        self._open()

    def _open(self) -> None:
        from .capture import Capture
        self._close_recorder()
        self._capture = Capture(self.source)
        if self._circuits is not None:
            from .godot_export import ensure_circuit
            ensure_circuit(self._capture.sim.roads[0], self._capture.meta()["circuit"], self._circuits)
        if self._record is not None:
            self.recorder = Recorder(self._record, self._capture.meta(), self._capture.sim.dt)
        if self._throttle:
            self._throttle.renew()

    def after_step(self, rate: float = 1.0) -> None:
        """`rate`: playback speed, so that the viewer can fill the time between packets."""
        if self.source.sim is not self._capture.sim:
            self._open()
        frame = self._capture.frame(rate)
        if self.recorder:
            self._write(frame._replace(rate=1.0))
        if self._throttle:
            self._throttle.send(lambda: pack_state(frame), lambda: pack_meta(self._capture.meta()))

    def _write(self, frame) -> None:
        try:
            self.recorder.append(frame)
        except OSError as problem:  # a full disk must not end the simulation
            print(f"recording stopped, {self.recorder.path} is incomplete: {problem}", flush=True)
            self._record = None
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
        if self._sender:
            self._sender.close()


def play(replay: Replay, sender, speed: float = 1.0, start: float = 0.0, clock=time.perf_counter, sleep=time.sleep) -> None:
    """Send a replay as if it were running now. Returns at its end."""
    if speed <= 0:
        raise ValueError("speed must be above 0")
    if not len(replay):
        return
    meta, throttle, began, shown = pack_meta(replay.meta), _Throttle(sender, clock), clock(), -1
    while shown < len(replay) - 1:
        k = replay.index(start + (clock() - began) * speed)
        if k != shown:
            throttle.send(lambda: _at_speed(replay, k, speed), lambda: meta)
            shown = k
        sleep(POLL_S)
    sender.send(_at_speed(replay, shown, speed))  # the throttle may have held the last step back


def _at_speed(replay: Replay, k: int, speed: float) -> bytes:
    record = np.array(replay.records[k:k + 1])
    record["head"]["rate"] = speed
    return record.tobytes()


def run_race(race, drivers, broadcast: Broadcast, realtime: bool = True, clock=time.perf_counter, sleep=time.sleep) -> None:
    """Drive a race to its end, in real time for a viewer or as fast as possible for a recording."""
    due = clock()
    while not race.finished:
        race.step(drivers.act())
        broadcast.after_step()
        due = max(due + race.sim.dt, clock() - race.sim.dt)  # a slow step is not made up by a burst
        if realtime and due > clock():
            sleep(due - clock())


def _describe(replay: Replay) -> str:
    meta = replay.meta
    lines = [f"{meta['track']} ({meta['circuit']}), {len(meta['cars'])} cars, {len(replay)} steps, {replay.duration:.1f} s"]
    if not len(replay):
        return lines[0]
    last, top = replay.records["cars"][-1], replay.channel("speed").max(axis=0) * 3.6
    for c in np.argsort(np.where(last["position"] == 0, 999, last["position"]), kind="stable"):
        state = "out" if last["flags"][c] & OUT else "finished" if last["flags"][c] & FINISHED else f"lap {last['lap'][c]}"
        lines.append(f"{last['position'][c]:3}  {meta['cars'][c]['name']:28} {state:9} best lap {last['best_lap'][c]:8.3f} s"
                     f"   top speed {top[c]:4.0f} km/h")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stream, play or inspect a simulation for the Godot viewer.")
    parser.add_argument("--port", type=int, default=PORT)
    commands = parser.add_subparsers(dest="command", required=True)
    race = commands.add_parser("race", help="run a race between rule-based drivers and stream it")
    race.add_argument("track")
    race.add_argument("--cars", type=int, default=22)
    race.add_argument("--laps", type=int, default=3)
    race.add_argument("--seed", type=int, default=0)
    race.add_argument("--wearing", action="store_true", help="simulate tyre wear and fuel, which also fills the tyre column")
    race.add_argument("--record", type=Path, metavar="FILE")
    race.add_argument("--fast", action="store_true", help="do not stream, only record, as fast as the computer can")
    race.add_argument("--circuits", type=Path, default=Path("godot/circuits"))
    for name, about in (("play", "send a recorded file"), ("info", "say what is in a recorded file")):
        command = commands.add_parser(name, help=about)
        command.add_argument("file", type=Path)
        if name == "play":
            command.add_argument("--speed", type=float, default=1.0)
            command.add_argument("--start", type=float, default=0.0, metavar="SECONDS")
    return parser


def _race(args) -> None:
    from f1sim.race.drivers import RaceDrivers
    from f1sim.race.race import Race
    race = Race(args.track, args.cars, args.laps, wearing=args.wearing, seed=args.seed)
    broadcast = Broadcast(race, None if args.fast else UdpSender(args.port), args.record, None if args.fast else args.circuits)
    try:
        run_race(race, RaceDrivers(race), broadcast, realtime=not args.fast)
    finally:
        if broadcast.recorder:
            print(f"replay: {broadcast.recorder.path}")
        broadcast.close()


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.command == "race" and args.fast and not args.record:
        parser.error("--fast only makes sense with --record")
    try:
        if args.command == "race":
            _race(args)
        elif args.command == "info":
            print(_describe(Replay(args.file)))
        else:
            play(Replay(args.file), UdpSender(args.port), args.speed, args.start)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
