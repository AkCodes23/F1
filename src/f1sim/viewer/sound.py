"""Plays the race: reads the cars from the window once a frame, and hands what sound_mix.py says to OpenAL through panda3d.

Without an audio device, or with files that cannot be made, everything here does nothing and costs nothing.
OpenAL places the sounds left and right; how loud and how high they are is worked out in sound_mix.py for each source.
"""
from __future__ import annotations

import builtins
from typing import NamedTuple

import numpy as np
from panda3d.core import Filename

from f1sim.sim.dynamics import FORCE
from f1sim.sim.runoff import RunOff
from f1sim.track.road import KERB_WIDTH_M

from . import cameras
from .settings import load_settings, save_settings
from .sound_bank import sound_files
from .sound_mix import CarSound, Ear, Mixer, Voice, guns

ABOARD = {cameras.ONBOARD: 1.0, cameras.CHASE: 0.75, cameras.TRACKSIDE: 0.0, cameras.HELICOPTER: 0.0}
VOLUME_STEP, FIRST_VOLUME = 0.1, 0.7
FAST_RATE, FAST_LEVEL = 2, 0.35      # playback faster than this is a blur: quieter
HALF_TRACK_M = 0.8                   # from the middle of the car to the middle of a tyre
CROWD_M = 350.0                      # along the road from the grandstands at the start line
MOTOR_W = 120e3                      # full power of the motor
SIMPLE_GEAR_MPS = 11.0               # the simple car has no gears: a change every so many m/s, for the ear only


class Moment(NamedTuple):
    """What the sounds need of all cars after one step."""
    rpm: np.ndarray
    pedal: np.ndarray
    speed: np.ndarray
    gear: np.ndarray
    slip: np.ndarray
    kerb: np.ndarray
    loose: np.ndarray
    electric: np.ndarray
    boost: np.ndarray
    hits: np.ndarray


def moment(sim, race=None) -> Moment:
    zero, v = np.zeros(sim.n_cars), np.abs(sim.v)
    if sim.car.dynamic:
        rpm, gear = sim.rpm.copy(), sim.gear.copy()
        slip = np.degrees(np.abs(sim.force[:, [FORCE["slip_front"], FORCE["slip_rear"]]]).max(axis=1))
    else:
        gear = np.minimum(v // SIMPLE_GEAR_MPS, 7).astype(int) + 1
        rpm, slip = 12000 * np.clip(v / (SIMPLE_GEAR_MPS * gear), 0.4, 1), zero
    beyond = np.maximum(sim.lateral + HALF_TRACK_M - sim.left, HALF_TRACK_M - sim.lateral - sim.right)
    road = sim.roads[0]
    width = np.where(road.kerb[sim.near], KERB_WIDTH_M, 0.0)
    beside = next((e for e in sim.effects if isinstance(e, RunOff)), None)
    loose = beyond > width if beside is None else beside.rolling.max(axis=1) > 0
    electric = zero if sim.condition is None else np.abs(sim.condition.outputs.ers_power) / MOTOR_W
    boost = next((e.boost for e in sim.effects if hasattr(e, "boost")), np.ones(sim.n_cars))
    outside = sim.held
    return Moment(rpm, sim.last_pedal.copy(), v, gear, slip, (beyond > 0) & (beyond < width) & ~outside, loose & ~outside,
                  np.array(electric), np.array(boost), zero if race is None else race.hits.copy())


class Loudspeakers:
    """panda3d's sounds by the name of their voice. A loop that is silent stops, and starts again when it is heard."""

    def __init__(self, manager, files):
        self.manager, self.files = manager, files
        self._voices: dict[str, tuple[str, object]] = {}
        self._shots: dict[str, list] = {}
        manager.setConcurrentSoundLimit(64)
        manager.audio3dSetListenerAttributes(0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1)

    def _open(self, name: str, loop: bool):
        made = self.manager.getSound(Filename.fromOsSpecific(str(self.files[name])), True)
        made.setLoop(loop)
        made.set3dMinDistance(10.0)  # every source is put nearer than this, so OpenAL leaves its level alone
        return made

    @staticmethod
    def _set(made, voice: Voice, volume: float) -> None:
        made.setVolume(voice.level * volume)
        made.setPlayRate(voice.rate)
        made.set3dAttributes(voice.pan, float(np.sqrt(max(1 - voice.pan**2, 0.0))), 0, 0, 0, 0)

    def play(self, voices: dict[str, Voice], shots: list[Voice], volume: float) -> None:
        for name in self._voices.keys() - voices.keys():
            self._voices.pop(name)[1].stop()
        for name, voice in voices.items():
            if name not in self._voices:
                self._voices[name] = (voice.sound, self._open(voice.sound, True))
            made = self._voices[name][1]
            self._set(made, voice, volume)
            if made.status() != made.PLAYING:
                made.play()
        for shot in shots:
            ready = self._shots.setdefault(shot.sound, [])
            made = next((s for s in ready if s.status() != s.PLAYING), None)
            if made is None:
                made = self._open(shot.sound, False)
                ready.append(made)
            self._set(made, shot, volume)
            made.play()

    def silence(self) -> None:
        self.play({}, [], 0.0)


def loudspeakers() -> Loudspeakers | None:
    """None without an audio device, and for pictures made without a window."""
    window = getattr(builtins, "base", None)  # panda3d puts it there
    if window is not None and window.windowType != "onscreen":
        return None
    manager = next(iter(getattr(window, "sfxManagerList", None) or []), None)
    if manager is None or not manager.isValid():
        return None
    files = sound_files()
    return Loudspeakers(manager, files) if files else None


class Sound:
    """The sound of one window. `advance` once a frame; it finds out by itself whether time stands still."""

    def __init__(self, speakers=None):
        saved = load_settings()
        volume = saved.get("volume", FIRST_VOLUME)
        self.volume = float(np.clip(volume, 0, 1)) if isinstance(volume, (int, float)) else FIRST_VOLUME
        self.muted, self.speakers = bool(saved.get("muted", False)), speakers
        self.mixer, self._was, self._now = Mixer(), None, None
        self._of, self._t, self._rain, self._heard = None, None, 0.0, ""
        self._stops: dict[int, float] = {}    # how far each stop in the pits had come

    @property
    def text(self) -> str:
        return "No sound device" if self.speakers is None else "Sound off" if self.muted else f"Volume {self.volume:.0%}"

    def toggle(self) -> None:
        self.muted = not self.muted
        save_settings(muted=self.muted)

    def turn(self, way: int) -> None:
        self.volume, self.muted = float(np.clip(round(self.volume + way * VOLUME_STEP, 2), 0, 1)), False
        save_settings(volume=self.volume, muted=False)

    def advance(self, view, dt: float, moving: bool = True) -> None:
        if self.speakers is None:
            return
        if self.muted or not moving or dt <= 0:
            self.speakers.silence()
            return
        voices, shots = self.listen(view, dt)
        self.speakers.play(voices, shots, self.volume * (FAST_LEVEL if view.play.rate > FAST_RATE else 1.0))

    def listen(self, view, dt: float) -> tuple[dict[str, Voice], list[Voice]]:
        """What is heard at the window's camera now."""
        self._look(view)
        cars, me = self._cars(view, view.play.blend), view.followed
        ear = _ear(view, cars[me])
        sim = view.sim
        others = [car if c != me and not sim.held[c] and car.rpm > 0 else car._replace(x=1e6) for c, car in enumerate(cars)]
        length = sim.tracks[0].length
        to_line = min(sim.s[me], length - sim.s[me])
        voices, shots = self.mixer.mix(cars[me], others, ear, dt, self._rain, 0.25 + 0.75 * float(np.exp(-(to_line / CROWD_M)**2)))
        if getattr(view, "crews", None):
            shots += guns(ear, self._stops, view.crews.film.now, cars)
        heard = view.session.radio_line(me) if hasattr(view.session, "radio_line") else ""
        if heard and heard != self._heard:
            shots.append(Voice("radio", 0.10))
        self._heard = heard
        return voices, shots

    def _look(self, view) -> None:
        sim, race = view.sim, getattr(view.session, "race", None)
        if self._of != (id(sim), view.followed):
            self.mixer.forget()
            self._of, self._was, self._t = (id(sim), view.followed), None, None
        clock = race.t if race is not None else float(sim.t.max())
        if clock != self._t:
            self._t, self._was = clock, self._now if self._was is not None else None
            self._now = moment(sim, race)
            self._was = self._was or self._now
            self._rain = view.session.telemetry.latest(view.followed).get("rain", 0.0) or 0.0

    def _cars(self, view, blend: float) -> list[CarSound]:
        was, now = self._was, self._now
        rpm, pedal, speed = (a + blend * (b - a) for a, b in ((was.rpm, now.rpm), (was.pedal, now.pedal), (was.speed, now.speed)))
        place = view.before[:, :3] + blend * (view.now[:, :3] - view.before[:, :3])
        heading = view.now[:, 3]
        vx, vy = speed * np.cos(heading), speed * np.sin(heading)
        out = getattr(getattr(view.session, "race", None), "out", np.zeros(len(rpm), dtype=bool))
        return [CarSound(0.0 if out[c] and speed[c] < 1 else float(rpm[c]), max(float(pedal[c]), 0.0), float(speed[c]), *map(float, place[c]),
                         float(vx[c]), float(vy[c]), int(now.gear[c]), float(now.slip[c]), bool(now.kerb[c]), bool(now.loose[c]),
                         float(now.electric[c]), float(now.boost[c]), int(now.hits[c])) for c in range(len(rpm))]


def _ear(view, own: CarSound) -> Ear:
    aboard = ABOARD.get(view.view, 0.75)  # a camera that this file does not know moves with the car
    shot = view.shot
    turn = np.radians(shot.rotation[1])
    at, moves = (shot.position[0], shot.position[2]), (own.vx, own.vy) if aboard else (0.0, 0.0)
    return Ear(float(at[0]), float(at[1]), float(shot.position[1]), *moves, (float(np.cos(turn)), float(-np.sin(turn))), aboard)
