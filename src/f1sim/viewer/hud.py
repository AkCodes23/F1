"""Everything that lies over the picture of a race: puts the panels together, fills them and finds what was clicked."""
from __future__ import annotations

from ursina import window

from f1sim.track.road import reference_lap

from . import style
from .controls import Banner, CircuitMenu, Help, Notice, Toolbar
from .driver_panel import DriverPanel
from .pitwall import TOP, PitWall
from .session import HumanSession
from .timing import OUT, PIT, Row, announcement, clock, lap_text, rows_of
from .tower import Tower
from .widgets import Panel, screen_width

ROWS_EVERY_S = 0.25      # gaps that change faster cannot be read
HINT_S = 12.0            # how long the driving keys stay on screen
DRIVING_HINT = "W throttle     S brake     A D steer     C view     H all keys"
BOX_HINT = "B new tyres"


class Hud:
    def __init__(self, view, title: str, circuits: dict[str, str], page: str, below: float = 0.0):
        """`below`: dp to leave free at the top right, for the learning curves."""
        session = self.session = view.session
        self.view, self.drives, self.can_box = view, view.player is not None, hasattr(session, "pit_request")
        boxes = self.drives and self.can_box
        self.tower = Tower(title, session.sim.n_cars, view.tints, view.look_from, tall=not hasattr(session, "tower"))
        self.driver = DriverPanel()
        self.wall = PitWall(session.telemetry, session.labels, page, TOP + below)
        actions = {"Circuits": view.toggle_menu, "-": view.play.slower, "+": view.play.faster, "Telemetry": view.toggle_telemetry,
                   "Keys": view.toggle_help, **{name: lambda n=name: view.set_view(n) for name in view.VIEWS}}
        if boxes:
            actions["Box"] = session.pit_request
        self.bar = Toolbar(actions, boxes)
        self.menu = CircuitMenu(circuits, session.sim.names[0], view.move_to)
        self.help = Help(self.drives, boxes)
        self.banner, self.loading = Banner(), Notice("loading", 0.4, 30)
        self.hint = Notice("hint", 0.78, 20)
        self.pole = reference_lap(session.sim.names[0], session.sim.car)
        self.rows: list[Row] = []
        self._due, self._aspect = 0.0, window.aspect_ratio
        self._hint_left = HINT_S if self.drives else 0.0
        self.refresh(force=True)
        self.tower.advance(0.0, at_once=session.sim.n_cars)

    @property
    def panels(self) -> list[Panel]:
        """From the one on top to the one at the back."""
        return [self.loading, self.hint, self.menu, self.help, self.banner, self.bar, self.wall, self.driver, self.tower]

    def refresh(self, force: bool = False) -> None:
        """After the simulation moved on."""
        view, session = self.view, self.session
        if self._due <= 0 or force:
            self._due = ROWS_EVERY_S
            self.rows = rows_of(session)
            self.tower.show(self.rows, view.followed, lap_text(session, view.followed), self._side())
            self.banner.show(*announcement(session))
        now = session.telemetry.latest(view.followed)
        if now:
            row = next(row for row in self.rows if row.car == view.followed)
            self.driver.show(row, now, view.tints[view.followed], self._words(row))
        self.wall.refresh(view.followed, force)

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
            return place + ("box this lap" if getattr(self.session, "player_called", False) else "you are driving")
        return place + ("a helper is driving" if row.helped else row.detail if self.tower.tall else row.gap)

    def advance(self, dt: float) -> None:
        """Every frame: what moves by itself, and the window's shape."""
        self._due -= dt
        if window.aspect_ratio != self._aspect:
            self._aspect = window.aspect_ratio
            for panel in self.panels:
                panel.arrange()
        view = self.view
        chosen = {view.view} | ({"Telemetry"} if self.wall.visible else set()) | ({"Keys"} if self.help.visible else set())
        if getattr(self.session, "player_called", False):
            chosen.add("Box")
        self.bar.show(chosen, view.play.rate, view.play.reached)
        self.tower.advance(dt)
        self._hint_left -= dt
        self.hint.show((DRIVING_HINT + (f"     {BOX_HINT}" if self.can_box else "")) if self._hint_left > 0 else "")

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
