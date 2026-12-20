"""On-screen telemetry for the car being followed. Shows only what the simulation computes."""
from __future__ import annotations

import numpy as np
from panda3d.core import NodePath

from . import style
from .pages import Page, fill, pages
from .timing import clock, where_text
from .widgets import Curves, Label, Panel, Shape

WIDTH, TOP = 480.0, 88.0
INNER = WIDTH - 2 * style.PAD
TABS_PER_ROW, TAB_H = 5, 34.0
TIMING_H = 104.0
CHART_H, CHART_GAP = 58.0, 32.0
FIGURE_H = 46.0
NOTE_H = 26.0
SHOWN_S = 15.0           # seconds of history in the charts
REFRESH_STEPS = 2        # redraw every other simulation step: 10 Hz
G_RADIUS, G_FULL = 40.0, 6.0


class PitWall(Panel):
    """Follows `car`. In the viewer T hides it, and P, a number key or a click on a tab turns the page."""

    def __init__(self, telemetry, labels, page: str = "", top: float = TOP):
        """`page`: title of the page to open, if this car has it."""
        self.pages = pages(telemetry.channels)
        self._tabs_h = TAB_H * -(-len(self.pages) // TABS_PER_ROW) if len(self.pages) > 1 else 0.0
        super().__init__("telemetry", (1, 0), (-WIDTH - style.EDGE, top), (WIDTH, 0))
        self.telemetry, self.labels, self._count = telemetry, labels, 0
        self.body: NodePath | None = None  # what belongs to the open page
        self._open(next((i for i, p in enumerate(self.pages) if p.title == page), 0))

    enabled = Panel.visible

    @property
    def page(self) -> Page:
        return self.pages[self._at]

    def next_page(self) -> None:
        self._open((self._at + 1) % len(self.pages))

    def turn_to(self, at: int) -> None:
        if 0 <= at < len(self.pages):
            self._open(at)

    def _open(self, at: int) -> None:
        if self.body:
            self.body.removeNode()
        self._at, self.body = at, self.root.attachNewNode("page")
        self.captions, self.lines, self.numbers = [], [], []
        charts, figures = self.page.charts, self.page.figures
        columns = 2 if any(f.title.endswith("FL FR RL RR") for f in figures) else 3
        figures_at = self._tabs_h + TIMING_H + len(charts) * (CHART_H + CHART_GAP) + 10
        height = figures_at + FIGURE_H * -(-len(figures) // columns) + (NOTE_H if self.page.note else 0) + 8
        self.size = (WIDTH, height)
        ground = Shape().rect(0, 0, WIDTH, height, style.INK, style.RADIUS)
        self._tabs(ground)
        for k, chart in enumerate(charts):
            self._chart(ground, chart, self._tabs_h + TIMING_H + CHART_GAP - 8 + k * (CHART_H + CHART_GAP))
        self._g_circle(ground)
        ground.node(self.body).setBin("fixed", self.layer - 1)  # under everything, the mark of the mouse included
        for k, figure in enumerate(figures):
            self._figure(figure, style.PAD + k % columns * INNER / columns, figures_at + k // columns * FIGURE_H, INNER / columns - 10)
        if self.page.note:
            Label(self.body, style.PAD, height - 20, 16, self.page.note, style.MUTED, width=INNER)
        self.title = Label(self.body, style.PAD, self._tabs_h + 22, 20, "", face="bold", width=330)
        self.timing = [Label(self.body, style.PAD, self._tabs_h + 46 + 20 * k, 16, "", tint, "figures", width=340)
                       for k, tint in enumerate((style.PAPER, style.MUTED, style.MUTED))]
        self.curves = Curves(self.body, 2.0)
        self.g_dot = Shape().disc(0, 0, 5, style.RED).node(self.body)

    def _tabs(self, ground: Shape) -> None:
        self.regions = {}
        if not self._tabs_h:
            return
        wide = WIDTH / TABS_PER_ROW
        for k, page in enumerate(self.pages):
            x, y, chosen = k % TABS_PER_ROW * wide, k // TABS_PER_ROW * TAB_H, k == self._at
            if chosen:
                ground.rect(x + 3, y + 3, wide - 6, TAB_H - 6, style.PAPER, 4)
            Label(self.body, x + wide / 2, y + TAB_H / 2, 17, page.tab, style.DARK_TEXT if chosen else style.MUTED,
                  align="center", width=wide - 12)
            self.regions[f"tab {k}"] = ((x + 3, y + 3, wide - 6, TAB_H - 6), lambda k=k: self._open(k))
        ground.rect(0, self._tabs_h, WIDTH, 1, style.FAINT)

    def _chart(self, ground: Shape, chart, y: float) -> None:
        Label(self.body, style.PAD, y - 12, 16, chart.title, style.MUTED, width=INNER * 0.62)
        self.captions.append(Label(self.body, WIDTH - style.PAD, y - 12, 17, "", face="figures", align="right", width=INNER * 0.36))
        ground.rect(style.PAD, y, INNER, CHART_H, (1, 1, 1, 0.06), 3)
        if chart.low < 0 < chart.high:
            ground.rect(style.PAD, y + CHART_H * chart.high / (chart.high - chart.low), INNER, 1, style.FAINT)
        self.lines += [(style.CHART[tint], name, y, chart.low, chart.high) for name, tint in chart.lines]

    def _figure(self, figure, x: float, y: float, width: float) -> None:
        Label(self.body, x, y + 10, 16, figure.title, style.MUTED, width=width)
        self.numbers.append(Label(self.body, x, y + 30, 18, "", face="figures", width=width))

    def _g_circle(self, ground: Shape) -> None:
        self.g_centre = np.array([WIDTH - style.PAD - G_RADIUS, self._tabs_h + 10 + G_RADIUS])
        for share in (0.5, 1.0):
            ground.ring(*self.g_centre, share * G_RADIUS, share * G_RADIUS - 1.2, (1, 1, 1, 0.3), 40)

    def refresh(self, car: int, force: bool = False) -> None:
        self._count += 1
        if not self.visible or (self._count % REFRESH_STEPS and not force):
            return
        now = self.telemetry.latest(car)
        if not now:
            return
        self.title.set(self.labels[car] + ("" if self.telemetry.live[car] else ", stopped: its last values"))
        for label, text in zip(self.timing, self._timing(car, now)):
            label.set(text)
        self._draw_lines(car)
        for text, chart in zip(self.captions, self.page.charts):
            text.set(fill(chart.caption, now))
        for text, figure in zip(self.numbers, self.page.figures):
            text.set(fill(figure.pattern, now))
        # As the driver feels it on a G meter: braking up, and a left turn throws the dot right.
        g = np.nan_to_num([now["lat_g"], now["long_g"]]) / G_FULL
        x, y = self.g_centre + G_RADIUS * g / max(1.0, np.hypot(*g))
        self.g_dot.setPos(x, -y, 0)

    def _draw_lines(self, car: int) -> None:
        samples, drawn = int(SHOWN_S / self.telemetry.sim.dt), []
        log = self.telemetry.recent(car, {name for _, name, *_ in self.lines}, samples)
        for tint, name, y, low, high in self.lines:
            values = log[name]
            x = WIDTH - style.PAD - INNER * np.arange(len(values))[::-1] / samples
            height = y + CHART_H * (1 - np.clip((values - low) / (high - low), 0, 1))
            known = np.isfinite(values)
            drawn.append((np.column_stack([x, height])[known], tint))
        self.curves.draw(drawn)

    def _timing(self, car: int, now: dict) -> tuple[str, str, str]:
        laps = self.telemetry.laps(car)
        last = laps[-1] if laps else None
        sectors = "  ".join(f"{t:.2f}" for t in last.sectors) if last else "-"
        standing = " (standing start)" if last and last.standing else ""
        return (where_text(now),
                f"Last {clock(last and last.time)}{standing}   Best {clock(self.telemetry.best_lap(car))}",
                f"Last sectors  {sectors}")
