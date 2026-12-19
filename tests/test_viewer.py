"""Renders a real frame off-screen in a separate process (Ursina allows one app per process)."""
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("ursina")


def test_viewer_renders_a_track_with_visible_road(tmp_path):
    from PIL import Image

    subprocess.run([sys.executable, "-m", "f1sim.viewer.app", "Monza", "--screenshots", str(tmp_path)],
                   check=True, timeout=120)
    overview = np.asarray(Image.open(tmp_path / "Monza_overview.png").convert("RGB")).astype(int)
    ride = np.asarray(Image.open(tmp_path / "Monza_ride.png").convert("RGB")).astype(int)
    # Asphalt is the only dark grey that is not greenish. Flicker against the ground left almost none visible.
    asphalt = (overview.max(axis=2) < 110) & (overview[..., 2] > overview[..., 1]) & (overview[..., 0] > 30)
    assert asphalt[120:800].any(axis=1).mean() > 0.85
    # Sky reaches the same row at both edges: the ride camera is not rolled.
    # Measured below the title panel, at the column where the sky reaches lowest between the trees.
    not_sky = ride[130:, :, 2] <= 200
    sky_left, sky_right = (np.argmax(side, axis=0).max() for side in (not_sky[:, :150], not_sky[:, -150:]))
    assert 0 < sky_left < 500 and abs(sky_left - sky_right) < 20


def test_unknown_track_exits_with_a_helpful_message():
    r = subprocess.run([sys.executable, "-m", "f1sim.viewer.app", "Imola"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "Monza" in r.stderr


SWITCH = """
from ursina import scene
from f1sim.viewer.race import HumanSession, RaceView, open_window
app = open_window("test", offscreen=True)
view = RaceView(HumanSession("Monza", "f1-2025", setup={"fuel": 10}), "", "")
view.ignore = True
counts = []
for name in ("Monaco", "Monza", "Monaco", "Monza"):
    view.play.faster()
    view.change_track(name)
    view.advance(0.2)
    for _ in range(3):
        app.step()
    assert view.sim.names == [name] and view.session.sim is view.sim
    counts.append(len(scene.entities))
print("COUNTS", counts[1], counts[3], view.play.rate)
"""


def test_changing_circuit_leaves_nothing_behind():
    r = subprocess.run([sys.executable, "-c", SWITCH], capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-2000:]
    before, after, rate = r.stdout.split("COUNTS ")[1].split()[:3]
    assert before == after and rate == "16"
