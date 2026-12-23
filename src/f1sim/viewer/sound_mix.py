"""Which sounds are heard how loud and how high at one moment. No graphics and no audio library here: sound.py plays the
result, tools/render_sound.py writes it to a file.

All levels are [E]: set so that the engine leads, wind and tyres follow, and the sum of a normal lap does not clip.
[P] marks what follows from physics: the note of the engine, the Doppler effect, sound that falls off with distance.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .sound_bank import ENGINE_RPM, MOTOR_CRANK_RPM, ROAD_MPS

SOUND_MPS = 343.0                  # speed of sound [P]
NEAREST = 6                        # other cars that are heard at once
HEARD_M = 350.0                    # further away a car is silent
FULL_M = 6.0                       # a source up to this near is as loud as made; from there half as loud at twice the way [P]
SILENT = 0.004                     # quieter than this is not played at all
FAR_LOOP = ENGINE_RPM[2]           # other cars have one loop for all speeds: their sound is far away and never jumps
LOAD_S = 0.045                     # how quickly the exhaust follows the pedal
SPOOL_S = 0.35                     # the turbine is slower
CUT_S, CUT_TO = 0.05, 0.25         # a change up cuts the engine this long, to this level
CRACKLES_PER_S = 9.0               # on the overrun at full engine speed
OVERRUN_RPM = 8000.0               # below this the exhaust does not crackle
SQUEAL_DEG = (3.0, 7.0)            # slip angle at which tyres begin to be heard and are loudest; 3 is the 90th percentile of a race [M]
RAIN_FULL_MMH = 12.0
HIT_EVERY_S = 0.6                  # cars that rub together knock once, not in every step
GUN_S = 0.15                       # a wheel gun begins this long before its nut is off, or tight [E]
FULL_PEDAL = 0.02                  # above this the throttle counts as pressed


class CarSound(NamedTuple):
    """One car at one moment."""
    rpm: float
    throttle: float                # 0 to 1
    speed: float                   # m/s
    x: float = 0.0
    y: float = 0.0
    up: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    gear: int = 1
    slip: float = 0.0              # degrees, of the axle that slides more
    kerb: bool = False
    loose: bool = False            # on grass or gravel
    electric: float = 0.0          # share of the motor's full power, driving or braking
    boost: float = 1.0             # share of the turbine's
    hits: int = 0                  # contacts so far


class Ear(NamedTuple):
    """Where the listener is. `aboard`: 1 on the followed car, 0.75 behind it, 0 beside the road."""
    x: float = 0.0
    y: float = 0.0
    up: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    right: tuple[float, float] = (1.0, 0.0)  # unit vector to the listener's right, seen from above
    aboard: float = 1.0


class Voice(NamedTuple):
    sound: str
    level: float
    rate: float = 1.0
    pan: float = 0.0               # -1 left to 1 right


def engine_blend(rpm: float) -> list[tuple[float, float]]:
    """(speed a loop was made for, share) of the one or two nearest: equal power, so the change between them is not heard."""
    made = np.array(ENGINE_RPM)
    k = int(np.clip(np.searchsorted(made, rpm) - 1, 0, len(made) - 2))
    along = float(np.clip((rpm - made[k]) / (made[k + 1] - made[k]), 0, 1))
    along = float(np.clip((along - 0.25) / 0.5, 0, 1))  # one loop alone near its own speed
    return [(speed, share) for speed, share in ((made[k], np.cos(along * np.pi / 2)), (made[k + 1], np.sin(along * np.pi / 2))) if share > 0.01]


def fall_off(metres: float) -> float:
    fade = np.clip((HEARD_M - metres) / (0.3 * HEARD_M), 0, 1)  # to nothing at the edge, instead of a click
    return float(FULL_M / max(metres, FULL_M) * fade)


def doppler(ear: Ear, car: CarSound, metres: float) -> float:
    """[P] How much higher a source sounds that comes nearer."""
    if metres < 0.5:
        return 1.0
    ex, ey = (ear.x - car.x) / metres, (ear.y - car.y) / metres    # from the car to the ear
    toward, away = car.vx * ex + car.vy * ey, ear.vx * ex + ear.vy * ey
    return float(np.clip((SOUND_MPS - away) / max(SOUND_MPS - toward, 100.0), 0.5, 2.0))


class Mixer:
    """Turns cars and an ear into voices. It remembers what has to be smooth: call it once a frame."""

    def __init__(self, seed: int = 0):
        self._rng = np.random.default_rng(seed)
        self.forget()

    def forget(self) -> None:
        """Another car is followed, or a new race: nothing carries over."""
        self._load = self._spool = self._squeal = 0.0
        self._cut, self._since_hit, self._gear, self._hits = 0.0, HIT_EVERY_S, None, None

    def mix(self, own: CarSound, others: list[CarSound], ear: Ear, dt: float, rain: float = 0.0,
            crowd: float = 0.3) -> tuple[dict[str, Voice], list[Voice]]:
        """(loops by name of the voice, sounds that begin now)."""
        voices, shots = {}, self._events(own, dt)
        away = float(np.hypot(np.hypot(own.x - ear.x, own.y - ear.y), own.up - ear.up))
        near = max(ear.aboard, fall_off(away))
        pitch, pan = (1.0, 0.0) if ear.aboard else (doppler(ear, own, away), _pan(ear, own))
        self._own_engine(voices, own, near, pitch, pan)
        self._own_car(voices, own, ear, near, pitch, pan)
        self._others(voices, others, ear)
        voices["rain"] = Voice("rain", 0.30 * min(rain / RAIN_FULL_MMH, 1)**0.5)
        voices["crowd"] = Voice("crowd", 0.10 * crowd * (1 - 0.7 * ear.aboard))
        shots = [shot._replace(level=shot.level * near, rate=shot.rate * pitch, pan=pan) for shot in shots]
        return {name: v for name, v in voices.items() if v.level > SILENT}, [s for s in shots if s.level > SILENT]

    def _events(self, own: CarSound, dt: float) -> list[Voice]:
        ease = lambda old, new, seconds: old + (new - old) * (1 - np.exp(-dt / seconds))
        up = self._gear is not None and own.gear > self._gear
        self._since_hit += dt
        hit = self._hits is not None and own.hits > self._hits and self._since_hit > HIT_EVERY_S
        self._gear, self._hits = own.gear, own.hits
        self._load = ease(self._load, own.throttle, LOAD_S)
        self._spool = ease(self._spool, own.boost * (0.35 + 0.65 * own.throttle), SPOOL_S)
        low, high = SQUEAL_DEG
        self._squeal = ease(self._squeal, float(np.clip((own.slip - low) / (high - low), 0, 1)) * min(own.speed / 15, 1), 0.06)
        self._cut = CUT_S if up else max(self._cut - dt, 0.0)
        shots = [Voice("shift", 0.38 * (0.4 + 0.6 * own.throttle), 0.9 + 0.02 * own.gear)] if up else []
        if hit:
            self._since_hit = 0.0
            shots.append(Voice("hit", 0.6, self._rng.uniform(0.85, 1.15)))
        overrun = np.clip((own.rpm - OVERRUN_RPM) / 4000, 0, 1) if own.throttle < FULL_PEDAL and self._load < 0.5 else 0.0
        if self._rng.random() < overrun * CRACKLES_PER_S * dt:
            shots.append(Voice(f"crackle_{self._rng.integers(3)}", self._rng.uniform(0.12, 0.34), self._rng.uniform(0.8, 1.25)))
        return shots

    def _own_engine(self, voices, own: CarSound, near: float, pitch: float, pan: float) -> None:
        cut = CUT_TO if self._cut > 0 else 1.0
        strength = (0.55 + 0.45 * own.rpm / 12000) * near * cut
        for made, share in engine_blend(own.rpm):
            rate = own.rpm / made * pitch
            voices[f"own on {made:.0f}"] = Voice(f"engine_on_{made:.0f}", 0.42 * share * strength * self._load**0.7, rate, pan)
            voices[f"own off {made:.0f}"] = Voice(f"engine_off_{made:.0f}", 0.24 * share * strength * (1 - self._load), rate, pan)
        turning = 0.45 + 0.75 * self._spool    # of 100,000 turns a minute
        voices["turbine"] = Voice("turbine", 0.055 * self._spool * near, turning * pitch, pan)
        voices["motor"] = Voice("motor", 0.045 * min(own.electric, 1) * near, own.rpm / MOTOR_CRANK_RPM * pitch, pan)

    def _own_car(self, voices, own: CarSound, ear: Ear, near: float, pitch: float, pan: float) -> None:
        share = own.speed / ROAD_MPS
        voices["wind"] = Voice("wind", 0.16 * share**2 * ear.aboard, 0.7 + 0.3 * share)  # felt only on the car
        voices["road"] = Voice("road", 0.05 * min(share, 1.5) * near, (0.6 + 0.4 * share) * pitch, pan)
        voices["squeal"] = Voice("squeal", 0.26 * self._squeal * near, (0.92 + 0.12 * self._squeal) * pitch, pan)
        if own.kerb and own.speed > 3:
            voices["kerb"] = Voice("kerb", 0.36 * min(0.4 + 0.6 * share, 1) * near, max(share, 0.1) * pitch, pan)
        if own.loose and own.speed > 2:
            voices["loose"] = Voice("loose", 0.42 * min(0.3 + share, 1) * near, (0.6 + 0.5 * share) * pitch, pan)

    def _others(self, voices, others: list[CarSound], ear: Ear) -> None:
        """`others`: with their place in the list as the name of the voice, so that a car keeps its own."""
        way = [np.hypot(np.hypot(car.x - ear.x, car.y - ear.y), car.up - ear.up) for car in others]
        muffled = 1 - 0.35 * (ear.aboard == 1)  # the own engine is right behind the driver
        for k in np.argsort(way)[:NEAREST]:
            car, metres = others[k], float(way[k])
            if metres > HEARD_M or car.rpm <= 0:
                continue
            rate, pan, level = car.rpm / FAR_LOOP * doppler(ear, car, metres), _pan(ear, car), fall_off(metres) * muffled
            for kind, loud in (("on", 0.36 * car.throttle**0.7), ("off", 0.20 * (1 - car.throttle))):
                voices[f"car {k} {kind}"] = Voice(f"engine_{kind}_{FAR_LOOP:.0f}", loud * level, rate, pan)


def guns(ear: Ear, before: dict, crews, cars: list[CarSound]) -> list[Voice]:
    """One shot for each nut that a crew begins to loosen or to tighten since the last call. `before`: time of each car's stop
    then, which this brings up to date. `crews`: those of stop_replay.py."""
    shots, now = [], {crew.car: crew.t for crew in crews}
    for crew in crews:
        car, was = cars[crew.car], before.get(crew.car, crew.t)
        level = 0.5 * fall_off(float(np.hypot(np.hypot(car.x - ear.x, car.y - ear.y), car.up - ear.up)))
        shots += [Voice("gun", level, 1.0 + 0.04 * k, _pan(ear, car)) for k, wheel in enumerate(crew.work.wheels)
                  for begins in (wheel.nut_off - GUN_S, wheel.tight - GUN_S) if was < begins <= crew.t and level > SILENT]
    before.clear()
    before.update(now)
    return shots


def _pan(ear: Ear, car: CarSound) -> float:
    dx, dy = car.x - ear.x, car.y - ear.y
    return float((dx * ear.right[0] + dy * ear.right[1]) / max(np.hypot(dx, dy), 4.0))
