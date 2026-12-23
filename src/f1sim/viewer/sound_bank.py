"""Every sound of the race window, made here by arithmetic: no recording is used, so there is no licence to keep.

    python -m f1sim.viewer.sound_bank --out out/sounds      writes them as WAV files, to listen to one by one

Loops have no seam: noise and pulses are shaped in a circle (by the Fourier transform of the whole loop). `LOOPS` says for
each loop which engine speed, road speed or turbine speed it was made for; sound_mix.py plays it faster or slower from there.

Marks: [P] physics, [E] estimate by eye on a spectrum; nobody compared them with a recording.
  [P] a four-stroke V6 fires three times per turn of the crank, so the note is rpm / 60 * 3: 600 Hz at 12,000 rpm
  [P] a V6 with 90 degrees between its banks and three crank pins fires 90 and 150 degrees apart in turn, which adds a
      lower tone at half the note: the growl of these engines. How much of it is left in the exhaust is [E]
  [E] the MGU-K at up to 50,000 rpm and the turbine near 100,000: the limits of the 2014 to 2025 rules as commonly
      quoted; the articles themselves were not read
"""
from __future__ import annotations

import argparse
import tempfile
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

RATE = 44100                       # samples per second
VERSION = 1                        # of the recipes: files of another one are made anew
CACHE = Path(__file__).resolve().parents[3] / "data" / "cache" / "sounds"
UNEVEN_DEG = 12.0                  # left of the 30 degrees once both banks have met in the exhaust [E]
FIRING_DEG = tuple(240 * k + part for k in range(3) for part in (0.0, 120.0 - UNEVEN_DEG))  # in a cycle of 720 degrees
ENGINE_RPM = (4500.0, 7000.0, 9500.0, 12000.0)        # speeds the engine loops are made for
TURBINE_RPM, MOTOR_CRANK_RPM = 100_000.0, 11_000.0
MOTOR_RATIO, MOTOR_POLES = 50_000 / 15_000, 3         # turns per turn of the crank, pairs of poles [E]
ROAD_MPS = 60.0                    # speed for which the sounds of road, wind and kerb are made
KERB_TOOTH_M = 0.65                # between the ridges of a kerb [E]
# (frequency in Hz, how long it rings in ms, strength) of exhaust and tail pipe [E]
LOUD_PIPE = ((340.0, 1.6, 1.0), (620.0, 1.5, 0.9), (1350.0, 1.0, 0.45), (2900.0, 0.6, 0.22), (5200.0, 0.35, 0.08))
SHUT_PIPE = ((280.0, 1.8, 1.0), (560.0, 1.5, 0.6), (1200.0, 0.8, 0.08))
LOUDEST = 0.89                     # peak of every file


def _rng(name: str) -> np.random.Generator:
    return np.random.default_rng(sum(name.encode()) * 7919)


def _wrap(signal: np.ndarray, response: np.ndarray) -> np.ndarray:
    """`signal` through a filter, in a circle: what rings on after the end is heard at the start."""
    n = len(signal)
    return np.fft.irfft(np.fft.rfft(signal) * np.fft.rfft(response, n), n)


def _band(noise: np.ndarray, low: float, high: float, steep: float = 2.0) -> np.ndarray:
    """Noise between two frequencies, with soft edges."""
    f = np.maximum(np.fft.rfftfreq(len(noise), 1 / RATE), 1e-3)
    return np.fft.irfft(np.fft.rfft(noise) / np.sqrt((1 + (low / f)**(2 * steep)) * (1 + (f / high)**(2 * steep))), len(noise))


def _unit(signal: np.ndarray, peak: float = LOUDEST) -> np.ndarray:
    signal = signal - signal.mean()
    return signal * (peak / np.abs(signal).max())


def _pipe(resonances) -> np.ndarray:
    t = np.arange(int(0.05 * RATE)) / RATE
    return sum(level * np.exp(-1000 * t / ring) * np.sin(2 * np.pi * f * t) for f, ring, level in resonances)


def engine(rpm: float, loud: bool) -> np.ndarray:
    """About a second at one engine speed, with full throttle or without. Each cylinder differs a little, and each stroke."""
    cycles = round(rpm / 120)
    n = round(cycles * 120 / rpm * RATE)
    rng = _rng(f"engine {rpm} {loud}")
    turns = (np.arange(cycles)[:, None] + np.array(FIRING_DEG) / 720).ravel() / cycles
    power = np.tile(rng.normal(1.0, 0.05 if loud else 0.12, len(FIRING_DEG)), cycles) * rng.normal(1.0, 0.05 if loud else 0.22, 6 * cycles)
    pulses, at = np.zeros(n), turns * n
    low = np.floor(at).astype(int)
    np.add.at(pulses, low % n, power * (1 - at + low))    # between two samples: shared out
    np.add.at(pulses, (low + 1) % n, power * (at - low))
    tone = _unit(_wrap(pulses, _pipe(LOUD_PIPE if loud else SHUT_PIPE)), 1.0)
    breath = _unit(_band(rng.normal(size=n), 900, 6000), 1.0) * _unit(np.abs(_wrap(pulses, np.exp(-np.arange(400) / 60))), 1.0)
    return _unit(np.tanh((2.2 if loud else 1.2) * (tone + (0.18 if loud else 0.10) * breath)))


def _tones(seconds: float, *partials) -> np.ndarray:
    """(frequency, strength, wobble in Hz) each, brought to whole turns per loop."""
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    made = np.zeros(n)
    for k, (f, level, wobble) in enumerate(partials):
        whole, slow = round(f * seconds) / seconds, (k + 1) / seconds
        made += level * np.sin(2 * np.pi * whole * t + wobble / slow * np.sin(2 * np.pi * slow * t))
    return made


def turbine() -> np.ndarray:
    turn = TURBINE_RPM / 60
    hiss = _unit(_band(_rng("turbine").normal(size=RATE), 1500, 5000), 1.0)
    return _unit(_tones(1.0, (turn, 1.0, 4), (2 * turn, 0.45, 7), (3 * turn, 0.12, 9)) + 0.45 * hiss)


def motor() -> np.ndarray:
    whine = MOTOR_CRANK_RPM / 60 * MOTOR_RATIO * MOTOR_POLES
    return _unit(_tones(1.0, (whine, 1.0, 1.5), (2 * whine, 0.5, 3), (whine / MOTOR_POLES, 0.25, 1)))


def squeal() -> np.ndarray:
    """Rubber that sticks and slips: a few unsteady tones close together, with a scrape below."""
    scrape = _unit(_band(_rng("squeal").normal(size=2 * RATE), 300, 1800), 1.0)
    return _unit(_tones(2.0, (655, 0.8, 9), (708, 1.0, 12), (1004, 0.45, 15), (1420, 0.3, 21), (2110, 0.12, 27)) + 0.9 * scrape)


def wind() -> np.ndarray:
    rng = _rng("wind")
    gusts = 1 + 0.18 * _unit(_band(rng.normal(size=3 * RATE), 0.3, 3), 1.0)
    return _unit(_band(rng.normal(size=3 * RATE), 60, 700, 1.0) * gusts)


def road() -> np.ndarray:
    """Tyres rolling: also heard outside, from every car."""
    return _unit(_band(_rng("road").normal(size=2 * RATE), 90, 1100, 1.0))


def kerb() -> np.ndarray:
    teeth = round(ROAD_MPS / KERB_TOOTH_M)
    pulses, rng = np.zeros(RATE), _rng("kerb")
    np.add.at(pulses, np.round(np.arange(teeth) / teeth * RATE).astype(int) % RATE, rng.normal(1.0, 0.12, teeth))
    return _unit(np.tanh(1.8 * _unit(_wrap(pulses, _pipe(((62.0, 14.0, 1.0), (185.0, 6.0, 0.6), (520.0, 1.6, 0.25)))), 1.0)))


def loose() -> np.ndarray:
    """Grass and gravel: a low rumble with stones in it."""
    rng = _rng("loose")
    stones = np.where(rng.random(2 * RATE) > 0.9985, rng.normal(size=2 * RATE), 0.0)
    return _unit(0.8 * _unit(_band(rng.normal(size=2 * RATE), 30, 260), 1.0) + 0.6 * _unit(_band(stones, 500, 4000), 1.0))


def rain() -> np.ndarray:
    rng = _rng("rain")
    drops = np.where(rng.random(3 * RATE) > 0.997, rng.normal(size=3 * RATE), 0.0)
    return _unit(_unit(_band(rng.normal(size=3 * RATE), 1200, 9000, 1.0), 0.5) + _unit(_wrap(drops, _pipe(((2300.0, 1.4, 1.0), (4100.0, 0.7, 0.6)))), 0.8))


def crowd() -> np.ndarray:
    """Many voices far away: noise in the range of speech that swells and falls, no word of it."""
    rng, n = _rng("crowd"), 6 * RATE
    parts = [_unit(_band(rng.normal(size=n), f / 1.3, f * 1.3), 1.0) * (1 + 0.6 * _unit(_band(rng.normal(size=n), 0.2, 2.5), 1.0)) * level
             for f, level in ((260, 0.7), (480, 1.0), (850, 0.6), (1700, 0.25))]
    return _unit(sum(parts))


def _burst(seconds: float, low: float, high: float, fall_ms: float, name: str) -> np.ndarray:
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    return _unit(_band(_rng(name).normal(size=n), low, high) * np.minimum(t / 0.0008, 1) * np.exp(-1000 * t / fall_ms) * np.minimum((seconds - t) / 0.004, 1))


def shift() -> np.ndarray:
    """The ignition is cut for a moment and the gases light in the exhaust."""
    return _unit(_burst(0.09, 90, 900, 14, "shift") + 0.5 * _burst(0.09, 900, 4000, 5, "shift high"))


def radio() -> np.ndarray:
    """Two short tones before a message."""
    t = np.arange(int(0.16 * RATE)) / RATE
    tone = np.where(t < 0.07, np.sin(2 * np.pi * 1480 * t), np.where(t > 0.09, np.sin(2 * np.pi * 1975 * t), 0.0))
    return _unit(tone * np.clip(np.minimum(t, 0.16 - t) / 0.004, 0, 1), 0.6)


def gun() -> np.ndarray:
    """A wheel gun: compressed air, and a hammer that strikes the nut faster and faster."""
    seconds = 0.32
    t = np.arange(int(seconds * RATE)) / RATE
    strikes, pulses = np.cumsum(np.linspace(1 / 38, 1 / 62, 12)), np.zeros(len(t))    # blows a second at the start and at the end [E]
    pulses[(strikes[strikes < seconds] * RATE).astype(int)] = 1.0
    ring = _wrap(pulses, _pipe(((980.0, 5.0, 1.0), (2350.0, 3.0, 0.8), (4700.0, 1.2, 0.5))))
    air = _band(_rng("gun").normal(size=len(t)), 1800, 9000)
    return _unit((_unit(ring, 1.0) + 0.5 * _unit(air, 1.0)) * np.minimum(t / 0.01, 1) * np.minimum((seconds - t) / 0.04, 1))


LOOPS = {**{f"engine_on_{rpm:.0f}": (lambda rpm=rpm: engine(rpm, True)) for rpm in ENGINE_RPM},
         **{f"engine_off_{rpm:.0f}": (lambda rpm=rpm: engine(rpm, False)) for rpm in ENGINE_RPM},
         "turbine": turbine, "motor": motor, "squeal": squeal, "wind": wind, "road": road, "kerb": kerb, "loose": loose,
         "rain": rain, "crowd": crowd}
SHOTS = {"shift": shift, "radio": radio, "gun": gun, "hit": lambda: _burst(0.35, 40, 1400, 55, "hit"),
         **{f"crackle_{k}": (lambda k=k: _burst(0.07, 200, 3500, 5 + 3 * k, f"crackle {k}")) for k in range(3)}}
ALL = {**LOOPS, **SHOTS}


@lru_cache(maxsize=None)
def sound(name: str) -> np.ndarray:
    """Samples of one sound, -1 to 1."""
    return ALL[name]()


def write_wav(path: Path, samples: np.ndarray, rate: int = RATE) -> None:
    """16 bits, one channel, or two for an array of (samples, 2)."""
    samples = np.asarray(samples)
    with wave.open(str(path), "wb") as file:
        file.setparams((1 if samples.ndim == 1 else samples.shape[1], 2, rate, 0, "NONE", ""))
        file.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def sound_files(folder: Path | None = None) -> dict[str, Path]:
    """Every sound as a file, made where it is missing: about a second, once."""
    for place in ((folder,) if folder else (CACHE, Path(tempfile.gettempdir()) / "f1sim_sounds")):
        try:
            place.mkdir(parents=True, exist_ok=True)
            files = {name: place / f"{name}_v{VERSION}.wav" for name in ALL}
            for name, path in files.items():
                if not path.exists():
                    part = path.with_suffix(".part")
                    write_wav(part, sound(name))
                    part.replace(path)
            return files
        except OSError:
            continue  # a folder that cannot be written
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Write every sound of the race window as a WAV file.")
    parser.add_argument("--out", type=Path, default=Path("out/sounds"))
    print("\n".join(str(path) for path in sound_files(parser.parse_args().out).values()))


if __name__ == "__main__":
    main()
