"""Recording and reading back, and what is captured from a simulation. No viewer is involved."""
import numpy as np
import pytest

from f1sim.viewer import replay
from f1sim.viewer.capture import Capture, Gaps, Ground, _positions, _to_car_ahead
from f1sim.viewer.session import HumanSession

META = {"track": "Monza", "circuit": "Monza-current", "cars": [{"name": "a"}, {"name": "b"}, {"name": "c"}]}


def make_frame(k, n=3):
    cars = np.zeros(n, replay.CAR)
    cars["x"], cars["speed"], cars["gear"], cars["last_lap"] = 10.0 * k + np.arange(n), k, 4, np.nan
    return replay.Frame(k, k * 0.05, 1.0, cars)


def recorded(path, steps=40):
    recorder = replay.Recorder(path, META, 0.05)
    for k in range(steps):
        recorder.append(make_frame(k))
    recorder.close()
    return recorder.path


def test_a_packet_comes_back_as_it_was_sent():
    sent = make_frame(7)
    got = replay.unpack(replay.pack_state(sent))
    assert got[:3] == sent[:3]
    assert got.cars.tobytes() == sent.cars.tobytes()
    assert replay.unpack(replay.pack_meta(META)) == META


@pytest.mark.parametrize("spoil, problem", [
    (lambda p: p[:10], "short"), (lambda p: b"XXXX" + p[4:], "not an F1"),
    (lambda p: p[:4] + b"\x63\x00" + p[6:], "version 99"), (lambda p: p[:-1], "damaged")])
def test_other_packets_are_refused(spoil, problem):
    with pytest.raises(ValueError, match=problem):
        replay.unpack(spoil(replay.pack_state(make_frame(1))))


def test_a_recording_is_read_back_step_by_step(tmp_path):
    saved = replay.Replay(recorded(tmp_path / "race.f1replay"))
    assert len(saved) == 40 and saved.meta == META and saved.duration == pytest.approx(39 * 0.05)
    np.testing.assert_allclose(saved.channel("x")[:, 1], 10.0 * np.arange(40) + 1)
    assert saved.packet(5) == replay.pack_state(make_frame(5))


def test_a_moment_outside_the_recording_is_its_nearest_end(tmp_path):
    saved = replay.Replay(recorded(tmp_path / "race.f1replay"))
    assert [saved.index(t) for t in (-3.0, 0.5, 900.0)] == [0, 10, 39]


def test_a_recording_cut_short_loses_only_its_last_step(tmp_path):
    path = recorded(tmp_path / "race.f1replay")
    cut = tmp_path / "cut.f1replay"
    cut.write_bytes(path.read_bytes()[:-20])
    assert len(replay.Replay(cut)) == 39


def test_an_empty_recording_can_be_opened(tmp_path):
    assert len(replay.Replay(recorded(tmp_path / "none", steps=0))) == 0


def test_recording_never_overwrites(tmp_path):
    first, second = recorded(tmp_path / "race.f1replay", 3), recorded(tmp_path / "race.f1replay", 5)
    assert first != second and len(replay.Replay(first)) == 3 and len(replay.Replay(second)) == 5


def test_another_file_is_refused(tmp_path):
    (tmp_path / "notes.txt").write_text("this is not a replay at all")
    with pytest.raises(ValueError, match="not a replay"):
        replay.Replay(tmp_path / "notes.txt")


def test_gap_is_the_time_since_the_leader_was_here():
    gaps, active = Gaps(), np.array([True, True])
    for k in range(100):  # both at 50 m/s, the second 100 m behind
        gap = gaps.update(np.array([50.0, 50.0]) * k * 0.05 - [0, 100], active, k * 0.05)
    np.testing.assert_allclose(gap, [0.0, 2.0], atol=1e-9)


def test_gap_is_unknown_before_the_leaders_first_place_and_for_a_car_that_is_out():
    gap = Gaps().update(np.array([0.0, -8.0, 50.0]), np.array([True, True, False]), 0.0)
    assert gap[0] == 0.0 and np.isnan(gap[1:]).all()


def test_places_and_gaps_to_the_car_ahead_leave_out_retired_cars():
    position = _positions(np.array([10.0, 99.0, 30.0, 20.0]), np.array([True, False, True, True]))
    assert position.tolist() == [3, 0, 1, 2]
    ahead = _to_car_ahead(np.array([5.0, np.nan, 0.0, 2.0]), position)
    np.testing.assert_allclose(ahead, [3.0, np.nan, np.nan, 2.0])


@pytest.mark.parametrize("car", ["f1", "f1-2025"])
def test_capturing_shows_the_car_and_changes_nothing(car):
    watched, alone = HumanSession("Spielberg", car), HumanSession("Spielberg", car)
    capture = Capture(watched)
    for _ in range(60):
        watched.step({"throttle"})
        alone.step({"throttle"})
        frame = capture.frame()
    for name in ("x", "y", "heading", "v", "steer", "s"):
        assert np.array_equal(getattr(watched.sim, name), getattr(alone.sim, name))
    assert frame.frame == 59 and frame.cars["speed"][0] == pytest.approx(watched.sim.v[0])
    assert frame.cars["throttle"][0] == 1.0 and frame.cars["position"][0] == 1
    assert (frame.cars["gear"][0] == replay.UNKNOWN) == (car == "f1")
    assert capture.meta()["circuit"] == ("Spielberg-classic" if car == "f1" else "Spielberg-current")


def test_a_car_stands_on_a_banked_hill_as_the_road_does():
    road = HumanSession("Spielberg", "f1-2025").sim.roads[0]
    track = road.track
    k = int(np.argmax(road.slope))
    height, pitch, _ = Ground(road).under(track.s[k:k + 1], np.array([track.w_left[k]]),
                                          np.arctan2(track.tangent[k:k + 1, 1], track.tangent[k:k + 1, 0]))
    assert height[0] == pytest.approx(road.height[k] + track.w_left[k] * np.tan(road.bank[k]), abs=0.01)
    assert pitch[0] == pytest.approx(road.slope[k], abs=0.005)
