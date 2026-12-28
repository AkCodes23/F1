"""Everything that lies over the picture of a race: puts the panels together, fills them and finds what was clicked."""
from __future__ import annotations

from ursina import held_keys, window

from f1sim.race.season import SEASON_FILE
from f1sim.track.road import reference_lap

from . import cameras, style
from .car_panel import CarPanel, faults
from .cockpit import Cockpit
from .controls import Banner, CircuitMenu, Notice, StartSignal, Toolbar
from .driver_panel import DriverPanel
from .driving import keys_held
from .key_help import KeyHelp
from .key_panel import GAP, KeyPanel
from .keys import works
from .pit_panel import PitPanel
from .pitwall import TOP, PitWall
from .pitwall import WIDTH as WALL_W
from .season_panel import SeasonPanel
from .session import HumanSession
from .start_lights import signal
from .timing import OUT, PIT, RACING, Row, announcement, at_rest, clock, lap_text, rows_of, stewards_note
from .tower import Tower
from .track_map import TrackMap
from .weather_menu import WeatherMenu
from .widgets import Panel, screen_width

ROWS_EVERY_S = 0.25      # gaps that change faster cannot be read
SAID_S = 3.0             # how long an answer such as "no longer in the race" stays


class Hud:
    def __init__(self, view, title: str, circuits: dict[str, str], page: str, below: float = 0.0):
        """`below`: dp to leave free at the top right, for the learning curves."""
        session = self.session = view.session
        self.view, self.can_box = view, hasattr(session, "pit_request")
        self.tower = Tower(title, session.sim.n_cars, view.tints, view.look_from, tall=not hasattr(session, "tower"))
        self.driver, self.cockpit, self.swapped = DriverPanel(), Cockpit(getattr(session, "laps", None)), set()
        self.car = CarPanel() if hasattr(session, "race") else None
        self.pit = PitPanel() if self.car else None
        self.map = TrackMap(view, view.tints)
        self.wall = PitWall(session.telemetry, session.labels, page, TOP + below)
        self.weather = WeatherMenu(self._pick_weather) if hasattr(session, "pick_weather") else None
        self.season = SeasonPanel(getattr(session, "path", SEASON_FILE), lambda: getattr(session, "season", None))
        self._make_controls()
        self.menu = CircuitMenu(circuits, session.sim.names[0], view.move_to)
        self.banner, self.loading = Banner(), Notice("loading", 0.4, 30)
        self.start = StartSignal()
        self.hint = Notice("hint", 0.64, 20)
        self.radio = Notice("radio", 0.7, 22)
        self.pole = reference_lap(session.sim.names[0], session.sim.car)
        self.rows: list[Row] = []
        self._due, self._aspect = 0.0, window.aspect_ratio
        self._kept = getattr(session, "kept", False)
        self._said_left = 0.0
        self.refresh(force=True)
        self.tower.advance(0.0, at_once=session.sim.n_cars)

    def _make_controls(self) -> None:
        """The buttons and the list of keys, which depend on whether the person drives."""
        view, drives = self.view, self.view.player is not None
        actions = {"-": view.play.slower, "+": view.play.faster, "Telemetry": view.toggle_telemetry,
                   "Keys": view.toggle_help, **{name: lambda n=name: view.set_view(n) for name in view.VIEWS}}
        for name, code, act in (("Circuits", "m", view.toggle_menu), ("Season", "y", view.toggle_season)):
            if works(view, code):
                actions[name] = act
        if drives and self.can_box:
            actions["Box"] = self.session.pit_request
        if hasattr(self.session, "take_over"):
            actions["Drive"] = view.take_wheel
        if self.weather:
            actions["Weather"] = self.toggle_weather
        self.bar = Toolbar(actions)
        self.help = KeyHelp(view)
        self.keys = KeyPanel(view, self.car.y + self.car.size[1] + GAP if self.car else TOP) if drives else None

    def swap_instruments(self) -> None:
        """The steering wheel in place of the short panel, or the other way round, for the present kind of view."""
        self.swapped ^= {self._aboard}

    @property
    def _aboard(self) -> bool:
        """Whoever drives, or looks from the car, sees the steering wheel unless it was swapped."""
        return self.view.followed == self.view.player or self.view.view == cameras.ONBOARD

    def _arrange_instruments(self) -> None:
        wheel = self._aboard not in self.swapped if self._aboard else self._aboard in self.swapped
        if wheel != self.cockpit.visible:
            self.cockpit.visible, self.driver.visible = wheel, not wheel
            self._show_driver()    # it stood still while the other one was shown
        shown = self.cockpit if wheel else self.driver
        self.map.place(self.tower.y + self.tower.size[1] if self.tower.visible else style.EDGE, self.wall.visible or bool(self.car or self.keys), (shown.x, shown.y), screen_width())

    def _arrange_right(self) -> None:
        """The car and the keys hang on the right wall, where the telemetry and the lamps of a start take their place. A stop takes that of
        the keys, since nobody drives by hand in the pit lane, and stands beside the telemetry."""
        free = not self.wall.visible
        if self.car:
            self.car.visible = free and not self.start.visible
        if self.pit:
            under = self.car.y + self.car.size[1] + GAP
            self.pit.place(*((0.0, under) if free else (WALL_W + GAP, TOP)))
        if self.keys:
            self.keys.visible = free and not (self.pit and self.pit.visible) and getattr(self.session, "at_the_wheel", True)
            self.keys.press(keys_held(held_keys))

    def change_driver(self) -> None:
        """The person took a car or gave it back."""
        self.bar.remove()
        self.help.remove()
        if self.keys:
            self.keys.remove()
        self._make_controls()
        self.refresh(force=True)

    def toggle_weather(self) -> None:
        if self.weather:
            self.weather.visible = not self.weather.visible
            self._show_weather()

    def _pick_weather(self, part: str, name: str) -> None:
        self.session.pick_weather(**{part: name})
        self._show_weather()

    def _show_weather(self) -> None:
        if self.weather and self.weather.visible:
            forecast = self.session.forecast
            self.weather.show(forecast.sky, forecast.picked, forecast.left(self.session.race.t))

    def say(self, text: str) -> None:
        self.loading.show(text)
        self._said_left = SAID_S

    @property
    def sheets(self) -> list[Panel]:
        """The large ones in the middle, of which one is open at most."""
        return [self.menu, self.help, self.season]

    def close_sheets(self) -> bool:
        """False if none was open."""
        was_open = [panel for panel in self.sheets if panel.visible]
        for panel in was_open:
            panel.visible = False
        return bool(was_open)

    @property
    def panels(self) -> list[Panel]:
        """From the one on top to the one at the back."""
        return [self.loading, self.hint, self.radio, self.menu, self.help, self.season, *([self.weather] if self.weather else []), self.start, self.banner, self.bar, self.wall,
                *(panel for panel in (self.pit, self.car, self.keys) if panel),
                self.cockpit, self.driver, self.map, self.tower]

    def refresh(self, force: bool = False) -> None:
        """After the simulation moved on."""
        view, session = self.view, self.session
        if self._due <= 0 or force:
            self._due = ROWS_EVERY_S
            self.rows = rows_of(session)
            self.tower.show(self.rows, view.followed, lap_text(session, view.followed), self._side())
            self.banner.show(*announcement(session))
            if self.car:
                self.car.show(faults(session.race.trouble, view.followed))
            self._show_weather()
            if getattr(session, "kept", False) and not self._kept:  # the season's tables with this race in them
                self.close_sheets()
                self.season.visible = True
            self._kept = getattr(session, "kept", False)
            if self.season.visible and hasattr(session, "outlook"):
                self.season.say(session.outlook)
        start = signal(session, view.followed)
        self.start.show(start)
        if start:       # in the same place, and it says the same in words
            self.banner.show("", "")
        self._show_driver()
        if self.pit:
            self.pit.show(view.crews.clock.of(view.followed))
        self.wall.refresh(view.followed, force)
        heard = session.radio_line(view.followed) if hasattr(session, "radio_line") else ""
        self.radio.show(f"Radio: {heard}" if heard else "")

    def _show_driver(self) -> None:
        view, telemetry = self.view, self.session.telemetry
        if now := telemetry.latest(view.followed):
            row = next(row for row in self.rows if row.car == view.followed)
            now = now if telemetry.live[view.followed] else at_rest(now)
            (self.cockpit if self.cockpit.visible else self.driver).show(row, now, view.tints[view.followed], self._words(row),
                                                                      stewards_note(self.session, row.car))

    def _side(self) -> str:
        """Beside the lap counter: your own laps while driving alone, else the real pole position's time."""
        if isinstance(self.session, HumanSession):
            return f"best {clock(self.session.best_lap)}   pole {clock(self.pole)}"
        return f"pole {clock(self.pole)}"

    def _words(self, row: Row) -> str:
        place = f"P{row.place}   " if row.place else ""
        if row.status == PIT:
            return place + "in the pit lane"
        if row.status == OUT:
            return place + ("off the track" if self.tower.tall else "out")
        if row.car == self.view.player:
            return place + ("box this lap" if getattr(self.session, "player_called", False) else self._whose_hands())
        if row.helped or self.tower.tall:
            return place + ("a helper is driving" if row.helped else row.detail)
        return place + self._around(row, both=self.cockpit.visible)

    def _whose_hands(self) -> str:
        if getattr(self.session, "waits_for_player", False):
            return "yours: press a driving key"
        return "you are driving" + (f", help {self.session.help_level}" if hasattr(self.session, "help_level") else "")

    def _around(self, row: Row, both: bool) -> str:
        """The car ahead in the race; the one behind where there is room for `both`, or nobody ahead."""
        k = self.rows.index(row)
        after = self.rows[k + 1] if k + 1 < len(self.rows) else None
        words = [f"{row.ahead} to {self.rows[k - 1].name}"] if k and row.ahead.startswith("+") else []
        if (both or not words) and after and after.ahead.startswith("+") and after.status == RACING:
            words.append(f"{after.name} {after.ahead} behind")
        return "   ".join(words) or row.gap

    def advance(self, dt: float) -> None:
        """Every frame: what moves by itself, and the window's shape."""
        self._due -= dt
        if window.aspect_ratio != self._aspect:
            self._aspect = window.aspect_ratio
            for panel in self.panels:
                panel.arrange()
        view = self.view
        self._arrange_instruments()
        self.map.advance()
        self._arrange_right()
        if self.cockpit.visible:
            c, blend = view.followed, view.play.blend
            self.cockpit.turn(view.before[c, 6] + blend * (view.now[c, 6] - view.before[c, 6]))
        chosen = {view.view} | ({"Telemetry"} if self.wall.visible else set()) | ({"Keys"} if self.help.visible else set())
        chosen |= {name for name, panel in (("Season", self.season), ("Circuits", self.menu)) if panel.visible}
        if getattr(self.session, "player_called", False):
            chosen.add("Box")
        if self.weather and self.weather.visible:
            chosen.add("Weather")
        if view.followed == view.player:
            chosen.add("Drive")
        self.bar.show(chosen, view.play.rate, view.play.reached)
        self.tower.advance(dt)
        for notice in (self.hint, self.loading, self.radio):
            notice.keep_right_of(self.tower.x + self.tower.size[0] if self.tower.visible else 0.0)
        if self._said_left > 0:
            self._said_left -= dt
            if self._said_left <= 0:
                self.loading.show("")
        if view.paused:
            self.hint.show("Paused     ENTER go on")
            return
        if getattr(self.session, "waits_for_player", False) and not any(panel.visible for panel in self.sheets):
            self.hint.show("The car's own driver still has it: press W, A, S or D and it is yours")
            return
        self.hint.show("")

    def point(self, across: float, up: float) -> None:
        """Mark what a click here would do. Coordinates are ursina's: heights of the window from its middle."""
        x, y = to_dp(across, up)
        found = next((panel for panel in self.panels if panel.covers(x, y)), None)
        for panel in self.panels:
            panel.hover(panel.region_at(x, y) if panel is found else None)

    def click(self, across: float, up: float) -> bool:
        """Do what was clicked. False if there is only the picture of the circuit."""
        x, y = to_dp(across, up)
        for panel in self.panels:
            if panel.covers(x, y):
                key = panel.region_at(x, y)
                if key is not None:
                    panel.regions[key][1]()
                return True
        return False

    def remove(self) -> None:
        for panel in self.panels:
            panel.remove()


def to_dp(across: float, up: float) -> tuple[float, float]:
    return across * style.SCREEN_H + screen_width() / 2, (0.5 - up) * style.SCREEN_H
