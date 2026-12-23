"""The season over the picture (Y): calendar with winners, and the tables of drivers and teams. It reads the season's file; the
points are those of race/points.py."""
from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import NamedTuple

from f1sim.race.roster import LIVERIES, TEAMS
from f1sim.race.season import Season, load

from . import style
from .controls import TOP_LAYER
from .widgets import Label, Panel, Shape

HEAD, ROW_H, FOOT = 116.0, 34.0, 26.0
ROUNDS_W, DRIVERS_W, TEAMS_W, GAP = 560.0, 470.0, 420.0, 34.0
WIDTH = ROUNDS_W + DRIVERS_W + TEAMS_W + 2 * GAP + 56
EMPTY_SIZE = (860.0, 220.0)
HOW = ("There is no season yet. Close this window and begin one:", "python -m f1sim.viewer.grand_prix --season",
       "Qualifying is worked out, you watch or drive the race, and the points are kept.")
COLOURS = {team.team: tuple(value / 255 for value in team.body) + (1.0,) for team in (*LIVERIES, *TEAMS)}


class Line(NamedTuple):
    place: str
    name: str
    team: str
    points: str
    more: str            # won in the last round
    wins: int
    share: float         # of the leader's points


class Stop(NamedTuple):
    """One round of the calendar."""
    number: int
    day: str
    name: str
    sprint: bool
    winner: str
    team: str
    next: bool


def tables(season: Season) -> tuple[list[Line], list[Line]]:
    """The drivers and the teams, first to last."""
    done = len(season.rounds)
    return tuple(_lines(season, table(), table(done - 1) if done else []) for table in (season.drivers, season.constructors))


def _lines(season: Season, now, before) -> list[Line]:
    if not season.rounds:   # nobody has a result: everyone from the entry list, without points
        return []
    had, most = {line.name: line.points for line in before}, max((line.points for line in now), default=0)
    lines = []
    for line in now:
        driver = isinstance(line.name, int)
        entry = season.entries[line.name] if driver else None
        won = line.points - had.get(line.name, 0)
        lines.append(Line(str(line.position), entry.name if driver else str(line.name), entry.team if driver else str(line.name),
                          f"{line.points:g}", f"+{won:g}" if won > 0 else "", line.places[0] if line.places else 0,
                          line.points / most if most else 0.0))
    return lines


def rounds(season: Season) -> list[Stop]:
    found = []
    for k, event in enumerate(season.calendar):
        winner = season.entries[season.rounds[k].race.ranked[0]] if k < len(season.rounds) else None
        day = date.fromisoformat(event.date)
        found.append(Stop(event.number, f"{day.day} {day:%b}", event.name.removesuffix(" Grand Prix"), event.sprint,
                          winner.name if winner else "", winner.team if winner else "", k == len(season.rounds)))
    return found


class SeasonPanel(Panel):
    """`season`: gives the one being raced, or None: then the file at `path` is read whenever the panel opens."""

    def __init__(self, path: Path, season: Callable[[], Season | None] = lambda: None):
        super().__init__("season", (0.5, 0.5), layer=TOP_LAYER)
        self.path, self._season, self._drawn, self.note = path, season, (), None
        self.visible = False

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, on: bool) -> None:
        if on:
            self.fill()
        Panel.visible.fset(self, on)

    def _read(self) -> tuple[Season | None, str]:
        if (season := self._season()) is not None:
            return season, ""
        try:
            return load(self.path), ""
        except FileNotFoundError:
            return None, ""
        except (OSError, ValueError) as error:
            return None, str(error)

    def fill(self) -> None:
        found = self._read()
        if found == self._drawn:
            return
        self._drawn, (season, error) = found, found
        self.root.getChildren().detach()
        self.highlight = self.root.attachNewNode("highlight")
        self.size = EMPTY_SIZE if season is None else (WIDTH, HEAD + max(len(season.calendar), len(season.entries)) * ROW_H + FOOT)
        self.offset = (-self.size[0] / 2, -self.size[1] / 2 + 24)
        self.arrange()
        ground = Shape().rect(0, 0, *self.size, style.INK_SOLID, style.RADIUS)
        self.note = Label(self.root, 280, 44, 19, "", style.AMBER, width=WIDTH - 640)
        self._words(error) if season is None else self._tables(ground, season)
        ground.node(self.root).setBin("fixed", self.layer - 1)

    def say(self, text: str) -> None:
        """What comes next in the season, which race control says too, but this panel lies over that."""
        if self.note and self._season() is not None:
            self.note.set(text)

    def _words(self, error: str) -> None:
        Label(self.root, 28, 42, 28, "Season", face="bold")
        for k, text in enumerate((error,) if error else HOW):
            Label(self.root, 28, 92 + 36 * k, 20, text, style.AMBER if k == 1 or error else style.PAPER, width=EMPTY_SIZE[0] - 56)

    def _tables(self, ground: Shape, season: Season) -> None:
        done = len(season.rounds)
        Label(self.root, 28, 42, 28, f"Season {season.year}", face="bold")
        Label(self.root, WIDTH - 28, 42, 20, f"{done} of {len(season.calendar)} rounds, {season.laps} lap{'s' if season.laps > 1 else ''} each", style.MUTED, align="right")
        x = 28.0
        self._heading(ground, x, ROUNDS_W, "CALENDAR", "")
        Label(self.root, x + 402, 88, 16, "WINNER", style.MUTED)
        for k, stop in enumerate(rounds(season)):
            self._round(ground, stop, x, HEAD + (k + 0.5) * ROW_H)
        x += ROUNDS_W + GAP
        drivers, teams = tables(season)
        for title, lines, wide in (("DRIVERS", drivers, DRIVERS_W), ("TEAMS", teams, TEAMS_W)):
            self._heading(ground, x, wide, title, "POINTS" if done else "")
            for k, line in enumerate(lines):
                self._line(ground, line, x, HEAD + (k + 0.5) * ROW_H, wide)
            if not done:
                Label(self.root, x, HEAD + ROW_H / 2, 19, "After the first race", style.MUTED)
            x += wide + GAP

    def _heading(self, ground: Shape, x: float, wide: float, left: str, right: str) -> None:
        Label(self.root, x, 88, 16, left, style.MUTED, "bold")
        Label(self.root, x + wide - 6, 88, 16, right, style.MUTED, align="right")
        ground.rect(x, 104, wide, 1, style.FAINT)

    def _round(self, ground: Shape, stop: Stop, x: float, y: float) -> None:
        if stop.next:
            ground.rect(x - 8, y - ROW_H / 2 + 2, ROUNDS_W + 8, ROW_H - 4, style.PAPER, 4)
        ink, soft = (style.DARK_TEXT, style.mix(style.DARK_TEXT, style.MUTED, 0.35)) if stop.next else (style.PAPER, style.MUTED)
        Label(self.root, x + 24, y, 18, str(stop.number), soft, "figures", "right")
        Label(self.root, x + 40, y, 17, stop.day, soft, width=66)
        Label(self.root, x + 112, y, 19, stop.name, ink, width=190)
        if stop.sprint:
            Label(self.root, x + 312, y, 14, "SPRINT", soft)
        if stop.winner:
            ground.rect(x + 388, y - 9, 5, 18, COLOURS.get(stop.team, style.MUTED))
        Label(self.root, x + 402, y, 19, "Next" if stop.next else stop.winner, ink, "bold" if stop.next else "text", width=ROUNDS_W - 408)

    def _line(self, ground: Shape, line: Line, x: float, y: float, wide: float) -> None:
        Label(self.root, x + 24, y, 18, line.place, style.MUTED, "figures", "right")
        ground.rect(x + 38, y - 9, 5, 18, COLOURS.get(line.team, style.MUTED))
        Label(self.root, x + 54, y - 2, 19, line.name, width=wide - 280)
        ground.rect(x + 54, y + 12, wide - 64, 2, (1, 1, 1, 0.08))
        ground.rect(x + 54, y + 12, max((wide - 64) * line.share, 0.5), 2, COLOURS.get(line.team, style.MUTED))
        Label(self.root, x + wide - 126, y - 2, 15, f"{line.wins} win{'s' if line.wins > 1 else ''}" if line.wins else "", style.MUTED, align="right")
        Label(self.root, x + wide - 66, y - 2, 15, line.more, style.GREEN, "figures", "right")
        Label(self.root, x + wide - 6, y - 2, 20, line.points, face="figures", align="right")
