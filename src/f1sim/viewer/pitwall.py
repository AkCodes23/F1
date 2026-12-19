"""On-screen telemetry for the car being followed. Shows only what the simulation computes."""
from __future__ import annotations

import numpy as np
from ursina import Entity, Mesh, Text, Vec3, color, destroy, window

from f1sim.sim.telemetry import WISHED

from .pages import Page, fill, pages

WIDTH, HEIGHT, MARGIN = 0.475, 0.665, 0.015
TOP_DROP = 0.315         # leaves room for the learning curves above
SHOWN_S = 15.0           # seconds of history in the charts
REFRESH_STEPS = 2        # redraw every other simulation step: 10 Hz
G_RADIUS, G_FULL = 0.052, 6.0
WHITE, GREY = color.rgb(0.95, 0.95, 0.95), color.rgb(0.62, 0.66, 0.70)
GREEN, RED, BLUE, AMBER = color.rgb(0.25, 0.85, 0.40), color.rgb(0.95, 0.28, 0.25), color.rgb(0.35, 0.70, 1.0), color.rgb(1.0, 0.75, 0.2)
COLOURS = {"white": WHITE, "green": GREEN, "red": RED, "blue": BLUE, "amber": AMBER}
CHART_PLACES = ((0.165, 0.075), (0.265, 0.055), (0.345, 0.045), (0.415, 0.065))  # top and height
ROW = 0.038


class PitWall(Entity):
    """Follows `car`. In the viewer T hides it and P turns to the next page."""

    def __init__(self, telemetry, labels, panel, clock, page: str = ""):
        """`page`: title of the page to open, if this car has it."""
        self.pages = pages(telemetry.channels)
        more = ROW * max(0, max(-(-len(p.figures) // 3) for p in self.pages) - 3)  # for the rows beyond the usual three
        left, top = window.top_right[0] - WIDTH - MARGIN, window.top_right[1] - TOP_DROP + more
        back = panel((left, top), WIDTH, HEIGHT + more)
        super().__init__(parent=back.parent, position=(left, top, 0))
        back.world_parent = self
        self.telemetry, self.labels, self.clock, self._count, self._foot = telemetry, labels, clock, 0, 0.621 + more
        self.body: Entity | None = None  # what belongs to the open page
        self.title = self._text(0.015, 0.012, 0.9)
        self.timing = self._text(0.015, 0.043, 0.75)
        self._g_circle()
        self._open(next((i for i, p in enumerate(self.pages) if p.title == page), 0))

    @property
    def page(self) -> Page:
        return self.pages[self._at]

    def next_page(self) -> None:
        self._open((self._at + 1) % len(self.pages))

    def _open(self, at: int) -> None:
        if self.body:
            for entity in reversed(self._made):  # children first: the library does not remove them with their parent
                destroy(entity)
        self._at, self.body = at, Entity(parent=self)
        self._made, self.captions, self.lines, self.numbers = [self.body], [], [], []
        for chart, (y, h) in zip(self.page.charts, CHART_PLACES):
            self._chart(chart, y, h)
        for k, figure in enumerate(self.page.figures):
            x, y = 0.015 + (k % 3) * 0.152, 0.497 + (k // 3) * ROW
            self._text(x, y, 0.55, GREY, figure.title)
            self.numbers.append(self._text(x, y + 0.014, 0.7))
        note = self.page.note or f"Not simulated yet: {', '.join(_missing_groups(self.telemetry.channels))}"
        self._text(0.015, self._foot, 0.55, GREY, note)
        turn = f"    P: next page ({at + 1} of {len(self.pages)}: {self.page.title})" if len(self.pages) > 1 else ""
        self._text(0.015, self._foot + 0.019, 0.55, GREY, f"T: hide telemetry{turn}")

    def _chart(self, chart, y: float, h: float) -> None:
        self._text(0.015, y - 0.021, 0.62, GREY, chart.title)
        self.captions.append(self._text(0.33, y - 0.021, 0.62))
        self._keep(Entity(parent=self.body, model="quad", origin=(-0.5, 0.5), position=(0.015, -y, -0.1),
                          scale=(WIDTH - 0.03, h), color=color.rgba(1, 1, 1, 0.07)))
        if chart.low < 0 < chart.high:
            zero = -y - h + h * -chart.low / (chart.high - chart.low)
            self._line([(0.015, zero), (WIDTH - 0.015, zero)], color.rgba(1, 1, 1, 0.25), 1)
        self.lines += [(self._line([(0, 0), (0.001, 0)], COLOURS[tint], 2), name, y, h, chart.low, chart.high)
                       for name, tint in chart.lines]

    def _keep(self, entity: Entity) -> Entity:
        if self.body:
            self._made.append(entity)
        return entity

    def _text(self, x, y, scale, tint=WHITE, text="") -> Text:
        return self._keep(Text(text, parent=self.body or self, position=(x, -y, -0.2), scale=scale, color=tint))

    def _line(self, points, tint, thickness) -> Entity:
        return self._keep(Entity(parent=self.body or self, color=tint, z=-0.15,
                                 model=Mesh(vertices=[Vec3(x, y, 0) for x, y in points], mode="line", thickness=thickness)))

    def _g_circle(self) -> None:
        self.g_centre = np.array([WIDTH - G_RADIUS - 0.02, -0.012 - G_RADIUS])
        a = np.linspace(0, 2 * np.pi, 41)
        for share in (0.5, 1.0):
            ring = self.g_centre + share * G_RADIUS * np.column_stack([np.cos(a), np.sin(a)])
            self._line(ring, color.rgba(1, 1, 1, 0.3), 1)
        self.g_dot = Entity(parent=self, model="circle", color=RED, scale=0.011, z=-0.2)

    def refresh(self, car: int, tint, force: bool = False) -> None:
        self._count += 1
        now = self.telemetry.latest(car)
        if not self.enabled or not now or (self._count % REFRESH_STEPS and not force):
            return
        self.title.text, self.title.color = self.labels[car], color.rgb(*tint)
        self.timing.text = self._timing(car, now)
        log = self.telemetry.table(car)
        samples = int(SHOWN_S / self.telemetry.sim.dt)
        for entity, name, y, h, low, high in self.lines:
            values = log[name][-samples:]
            known = np.isfinite(values)
            x = WIDTH - 0.015 - (WIDTH - 0.03) * np.arange(len(values))[::-1] / samples
            height = -y - h + h * np.clip((values - low) / (high - low), 0, 1)
            entity.enabled = bool(known.sum() > 1)
            if entity.enabled:
                entity.model.vertices = [Vec3(a, b, 0) for a, b in zip(x[known], height[known])]
                entity.model.generate()
        for text, chart in zip(self.captions, self.page.charts):
            text.text = fill(chart.caption, now)
        for text, figure in zip(self.numbers, self.page.figures):
            text.text = fill(figure.pattern, now)
        # As the driver feels it on a G meter: braking up, and a left turn throws the dot right.
        g = np.nan_to_num([now["lat_g"], -now["long_g"]]) / G_FULL
        self.g_dot.position = (*(self.g_centre + G_RADIUS * g / max(1.0, np.hypot(*g))), -0.2)

    def _timing(self, car: int, now: dict) -> str:
        laps, clock = self.telemetry.laps(car), self.clock
        last = laps[-1] if laps else None
        delta = "" if np.isnan(now["delta"]) else f"   {now['delta']:+.2f} s to best"
        sectors = "  ".join(f"{t:.2f}" for t in last.sectors) if last else "-"
        lap = f"Lap {now['lap']:.0f}" if now["lap"] else "Out lap"
        return (f"{lap}, sector {now['sector']:.0f}   {clock(now['lap_time'])}{delta}\n"
                f"Last {clock(last and last.time)}{' (standing start)' if last and last.standing else ''}\n"
                f"Best {clock(self.telemetry.best_lap(car))}\nLast sectors  {sectors}")


def _missing_groups(channels) -> list[str]:
    """Channel groups the car model lacks, marked "part" where it has some of what a real car measures."""
    have = {ch.group for ch in channels if ch.modelled}
    real = {ch.group for ch in WISHED}
    lacking = dict.fromkeys(ch.group for ch in channels if not ch.modelled)
    return [f"{group} (part)" if group in have else group for group in lacking if group in real or group not in have]
