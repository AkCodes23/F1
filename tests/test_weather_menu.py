"""The weather menu in the race window, off-screen, in a process of its own."""
import pytest

from tests.test_race_view import TOWER, run

pytest.importorskip("ursina")

PICK = TOWER + """
view = RaceView(RaceSession("Spielberg", cars=3, laps=5), "", "")
view.ignore = True
session, menu = view.session, view.hud.weather
assert not menu.visible
view.input("v")
assert menu.visible
view.advance(0.05)
view.click(*middle(view, menu, "Rain"))
view.click(*middle(view, menu, "Strong"))
before = session.race.t
for _ in range(40):
    view.advance(0.05)
assert session.race.t > before and menu.visible  # the race goes on behind it
assert session.forecast.picked == {"sky": "Rain", "wind": "Strong"}
assert view.rain.parts is None or view.rain._cover < 0.1  # not at once
for _ in range(int(170 / session.sim.dt)):
    session.step()
for _ in range(200):
    view.advance(0.05)
assert session.forecast.sky.weather.rain > 1 and view.rain._cover > 0.5
assert "mm/h" in menu._now.text and "in 0:" in menu._change.text or "in 1:" in menu._change.text
view.click(*middle(view, view.hud.bar, "Weather"))
assert not menu.visible
app.step()
"""


def test_weather_is_picked_by_click_and_comes_on_slowly_in_the_picture():
    run(PICK)
