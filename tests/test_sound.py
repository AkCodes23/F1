"""The sounds of the race window, judged by their spectrum: nothing is played, and no audio device is needed."""
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from f1sim.race.pit_crew import plan_work
from f1sim.viewer import cameras
from f1sim.viewer.sound import Sound
from f1sim.viewer.sound_bank import ALL, ENGINE_RPM, LOOPS, RATE, engine, sound, sound_files
from f1sim.viewer.sound_mix import CarSound, Ear, Mixer, doppler, engine_blend, fall_off, guns

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from render_sound import follows, render  # noqa: E402

DT = 1 / 60


@pytest.fixture(autouse=True)
def own_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("F1SIM_SETTINGS", str(tmp_path / "viewer.json"))


def strongest(samples, low, high):
    freqs, loud = np.fft.rfftfreq(len(samples), 1 / RATE), np.abs(np.fft.rfft(samples))
    return freqs[np.where((freqs > low) & (freqs < high), loud, 0).argmax()]


@pytest.mark.parametrize("rpm", ENGINE_RPM)
def test_a_v6_fires_three_times_a_turn_and_growls_an_octave_lower(rpm):
    samples, note = engine(rpm, True), rpm / 60 * 3
    assert strongest(samples, 0.7 * note, 1.4 * note) == pytest.approx(note, rel=0.01)
    assert strongest(samples, 0.3 * note, 0.7 * note) == pytest.approx(note / 2, rel=0.01)


@pytest.mark.parametrize("name", list(ALL))
def test_every_sound_is_finite_not_too_loud_and_loops_have_no_seam(name):
    samples = sound(name)
    assert np.isfinite(samples).all() and 0.3 < np.abs(samples).max() <= 0.9
    if name in LOOPS:
        steps = np.abs(np.diff(samples))
        assert abs(samples[0] - samples[-1]) <= steps.max()


def test_engine_loops_change_over_at_equal_power():
    for rpm in np.linspace(3000, 13000, 60):
        assert sum(share**2 for _, share in engine_blend(rpm)) == pytest.approx(1.0, abs=1e-3)


def test_a_car_that_comes_nearer_sounds_higher_and_fades_with_distance():
    ear = Ear(aboard=0.0)
    coming, going = CarSound(11000, 1, 80, x=100, vx=-80), CarSound(11000, 1, 80, x=100, vx=80)
    assert doppler(ear, coming, 100) == pytest.approx(343 / 263) and doppler(ear, going, 100) == pytest.approx(343 / 423)
    levels = [fall_off(metres) for metres in (5, 20, 80, 200, 349, 400)]
    assert levels == sorted(levels, reverse=True) and levels[0] == 1 and levels[-1] == 0


def test_what_the_car_does_is_heard():
    def heard(**changes):
        mixer, car = Mixer(), CarSound(11000, 1.0, 70)._replace(**changes)
        for _ in range(30):
            voices, _ = mixer.mix(car, [], Ear(), DT)
        return {name: voice.level for name, voice in voices.items()}
    plain = heard()
    assert {"turbine", "wind", "road"} <= plain.keys() and not {"kerb", "loose", "squeal", "motor"} & plain.keys()
    assert "kerb" in heard(kerb=True) and "loose" in heard(loose=True) and "squeal" in heard(slip=8.0) and "motor" in heard(electric=1.0)
    assert heard(speed=30.0)["wind"] < plain["wind"]


def test_a_change_up_is_one_short_cut_and_a_contact_one_knock():
    mixer = Mixer()
    mixer.mix(CarSound(11800, 1, 60, gear=4), [], Ear(), DT)
    _, shots = mixer.mix(CarSound(10200, 1, 60, gear=5, hits=1), [], Ear(), DT)
    assert sorted(shot.sound for shot in shots) == ["hit", "shift"]
    _, shots = mixer.mix(CarSound(10200, 1, 60, gear=5, hits=2), [], Ear(), DT)
    assert not shots


def test_wheel_guns_run_twice_for_each_wheel():
    work, before, shots = plan_work(np.random.default_rng(1), 2.4), {}, []
    for t in np.arange(-1.0, 3.5, 0.05):
        shots += guns(Ear(x=5.0), before, [SimpleNamespace(car=0, t=t, work=work)], [CarSound(4000, 0, 0)])
    assert len(shots) == 8 and {shot.sound for shot in shots} == {"gun"}
    assert not guns(Ear(x=900.0), {0: -1.0}, [SimpleNamespace(car=0, t=3.0, work=work)], [CarSound(4000, 0, 0)])


def test_volume_and_mute_are_remembered():
    first = Sound(None)
    first.turn(-1)
    first.toggle()
    again = Sound(None)
    assert again.volume == pytest.approx(0.6) and again.muted and again.text == "No sound device"
    again.turn(1)
    assert not again.muted and again.volume == pytest.approx(0.7)


def test_without_a_device_nothing_is_worked_out_and_mute_is_silent():
    Sound(None).advance(None, DT)       # would fail on the missing window if it looked
    played = []
    muted = Sound(SimpleNamespace(silence=lambda: played.append("silence"), play=lambda *_: played.append("sound")))
    muted.toggle()
    muted.advance(None, DT)
    assert played == ["silence"]


def test_files_are_made_once(tmp_path):
    files = sound_files(tmp_path)
    made = {path: path.stat().st_mtime_ns for path in files.values()}
    assert sound_files(tmp_path) == files and all(path.stat().st_mtime_ns == t for path, t in made.items()) and files.keys() == ALL.keys()


def test_the_rendered_race_follows_the_engine_and_leaves_the_race_alone():
    from f1sim.viewer.grand_prix import RaceSession
    listened, alone = (RaceSession("Spielberg", 3, 3, seed=2) for _ in range(2))
    samples, rpm, _ = render(listened, 24.0, cameras.CHASE)
    while alone.race.t < listened.race.t - 1e-9:
        alone.step()
    state = lambda s: hashlib.sha1(np.column_stack([s.sim.x, s.sim.y, s.sim.v, s.sim.rpm]).tobytes()).hexdigest()
    assert state(listened) == state(alone)
    pairs = follows(samples, rpm)
    assert len(pairs) > 60 and np.ptp(pairs[:, 0]) > 100
    assert np.mean(np.abs(pairs[:, 1] / pairs[:, 0] - 1) < 0.03) > 0.95
    assert 0.02 < np.sqrt((samples**2).mean()) and np.mean(np.abs(samples) > 1) < 0.001
