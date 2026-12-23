"""Writes what a race sounds like to a WAV file, without an audio device, and checks that the engine's note follows the engine.

    python tools/render_sound.py --track Spielberg --seconds 80 --view chase --out out/lap.wav

The mix is that of the window (viewer/sound.py and sound_mix.py); only the playing is done here, with NumPy. The check reads
the file again: in every piece of 0.1 s, the strongest tone near three times the turns of the crank a second.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from f1sim.viewer import cameras
from f1sim.viewer.landscape import BARRIER_M
from f1sim.viewer.sound import Sound
from f1sim.viewer.sound_bank import RATE, sound, write_wav
from f1sim.viewer.sound_mix import Voice
from f1sim.viewer.trackside import barrier_distances
from f1sim.viewer.tv_cameras import Operator, TvCameras

FRAMES_PER_S, PIECE_S = 60, 0.1


class Recorder:
    """Plays voices into an array, as Loudspeakers does into OpenAL: level and rate glide from frame to frame."""

    def __init__(self, seconds: float):
        self.sound = np.zeros((int((seconds + 1) * RATE), 2))
        self.at, self._places, self._was = 0, {}, {}

    def play(self, voices: dict[str, Voice], shots: list[Voice], volume: float) -> None:
        n = RATE // FRAMES_PER_S
        for name in self._was.keys() | voices.keys():
            was, now = self._was.get(name), voices.get(name)
            was, now = was or now._replace(level=0.0), now or was._replace(level=0.0)
            self._add(name, was, now, n, volume)
        for shot in shots:
            samples = sound(shot.sound)
            places = np.arange(0, len(samples) - 1, shot.rate)
            self._mix(np.interp(places, np.arange(len(samples)), samples) * shot.level * volume, shot.pan, self.at)
        self._was, self.at = voices, self.at + n

    def _add(self, name: str, was: Voice, now: Voice, n: int, volume: float) -> None:
        samples, start = sound(now.sound), self._places.get(name, 0.0)
        places = start + np.cumsum(np.linspace(was.rate, now.rate, n))
        self._places[name] = places[-1] % len(samples)
        self._mix(np.interp(places, np.arange(len(samples)), samples, period=len(samples)) * np.linspace(was.level, now.level, n) * volume,
                  now.pan, self.at)

    def _mix(self, samples: np.ndarray, pan: float, at: int) -> None:
        room = self.sound[at: at + len(samples)]
        angle = (pan + 1) * np.pi / 4  # equal power
        room += samples[: len(room), None] * np.array([np.cos(angle), np.sin(angle)]) * np.sqrt(2)

    def silence(self) -> None:
        self.play({}, [], 0.0)


class Listener:
    """As much of RaceView as the sound needs, without a window."""

    def __init__(self, session, view: str, followed: int):
        self.session, self.sim, self.view, self.followed = session, session.sim, view, followed
        self.play, self.track = SimpleNamespace(blend=1.0, rate=1), session.sim.roads[0].track
        flat = np.zeros(len(self.track.s))
        self.towers = Operator(TvCameras(self.track, flat, barrier_distances(self.track, BARRIER_M)))
        self.before = self.now = self._places()
        self.look()

    def _places(self) -> np.ndarray:
        s = self.sim
        return np.column_stack([s.x, s.y, np.zeros(s.n_cars), s.heading])

    def step(self) -> None:
        self.session.step()
        self.before, self.now = self.now, self._places()

    def look(self) -> None:
        place = self.before + self.play.blend * (self.now - self.before)
        pose = (*place[self.followed], 0.0, 0.0)
        self.shot = {cameras.ONBOARD: lambda: cameras.onboard(pose), cameras.CHASE: lambda: cameras.chase(pose, pose[3]),
                     cameras.TRACKSIDE: lambda: self.towers.film(np.array([*place[self.followed], 0.0, 0.0]), float(self.sim.s[self.followed]), self.sim.dt)}[self.view]()


def render(session, seconds: float, view: str = cameras.CHASE, followed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """(samples, engine speed at every frame, ms of computing per frame)."""
    recorder, window = Recorder(seconds), Listener(session, view, followed)
    heard, dt, owed, spent = Sound(recorder), 1 / FRAMES_PER_S, 0.0, 0.0
    heard.volume, heard.muted, speeds = 0.7, False, []
    for _ in range(int(seconds * FRAMES_PER_S)):
        owed += dt
        while owed >= session.sim.dt:
            window.step()
            owed -= session.sim.dt
        window.play.blend = owed / session.sim.dt
        window.look()
        began = perf_counter()
        voices, shots = heard.listen(window, dt)
        spent += perf_counter() - began
        recorder.play(voices, shots, heard.volume)
        was, now = heard._was, heard._now
        speeds.append(was.rpm[followed] + window.play.blend * (now.rpm - was.rpm)[followed])
    return recorder.sound[: recorder.at], np.array(speeds), 1000 * spent / len(speeds)


def follows(samples: np.ndarray, rpm: np.ndarray, rate: int = RATE) -> np.ndarray:
    """(expected, found) note in Hz of every piece in which the engine speed is steady to 2%."""
    mono, n, frames = samples.mean(axis=1), int(PIECE_S * rate), int(PIECE_S * FRAMES_PER_S)
    freqs, pairs = np.fft.rfftfreq(8 * n, 1 / rate), []
    for k in range(len(rpm) // frames):
        turns = rpm[k * frames: (k + 1) * frames]
        if turns.min() < 4000 or np.ptp(turns) > 0.02 * turns.mean():
            continue
        note = turns.mean() / 60 * 3
        loud = np.abs(np.fft.rfft(mono[k * n: (k + 1) * n] * np.hanning(n), 8 * n)) * ((freqs > 0.7 * note) & (freqs < 1.4 * note))
        pairs.append((note, freqs[loud.argmax()]))
    return np.array(pairs)


def main() -> None:
    from f1sim.viewer.grand_prix import RaceSession
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--track", default="Spielberg")
    parser.add_argument("--cars", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=80.0)
    parser.add_argument("--view", choices=cameras.VIEWS, default=cameras.CHASE)
    parser.add_argument("--follow", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("out/lap.wav"))
    args = parser.parse_args()
    samples, rpm, ms = render(RaceSession(args.track, args.cars, 5), args.seconds, args.view, args.follow)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_wav(args.out, samples)
    pairs = follows(samples, rpm)
    off = np.abs(pairs[:, 1] / pairs[:, 0] - 1)
    print(f"{args.out}: {len(samples) / RATE:.0f} s, peak {np.abs(samples).max():.2f}, mean level {np.sqrt((samples**2).mean()):.3f}, "
          f"clipped {np.mean(np.abs(samples) > 1):.2%}")
    print(f"the note is within 3% of rpm / 60 * 3 in {np.mean(off < 0.03):.0%} of {len(pairs)} pieces, median error {np.median(off):.2%}")
    print(f"working out the mix: {ms:.3f} ms a frame")


if __name__ == "__main__":
    main()
