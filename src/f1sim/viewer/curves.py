"""The learning curves in the window that shows training while it runs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from ursina import Entity, destroy, time

from . import style
from .pitwall import TOP
from .pitwall import WIDTH as PANEL_W
from .session import LiveSession
from .widgets import Curves, Label, Panel, Shape

LIVE_REFRESH_S = 5.0     # how often to look for a newer checkpoint
PANEL_H, CHART_Y, CHART_H = 214.0, 48.0, 138.0
ROOM = PANEL_H + 12      # what the telemetry below has to leave free


class LearningCurves(Entity):
    """Share of random starts each run still crashes, against training minutes. Refreshes itself."""

    def __init__(self, session: LiveSession, view, follow: Path | None):
        """`follow`: folder to watch for the next round of training, which then replaces the cars shown."""
        super().__init__()
        self.session, self.view, self.follow, self.due = session, view, follow, 0.0
        self.panel = Panel("learning", (1, 0), (-PANEL_W - style.EDGE, TOP), (PANEL_W, PANEL_H))
        root, inner = self.panel.root, PANEL_W - 2 * style.PAD
        shape = Shape().rect(0, 0, PANEL_W, PANEL_H, style.INK, style.RADIUS)
        shape.rect(style.PAD, CHART_Y, inner, CHART_H, (1, 1, 1, 0.06), 3).node(root)
        Label(root, style.PAD, 24, 19, "Crash rate during training", face="bold")
        Label(root, style.PAD + 6, CHART_Y + 12, 16, "100%", style.MUTED)
        Label(root, style.PAD + 6, CHART_Y + CHART_H - 10, 16, "0%", style.MUTED)
        self.span = Label(root, PANEL_W - style.PAD, PANEL_H - 14, 16, "", style.MUTED, align="right")
        self.lines = Curves(root, 3.0)
        self.refresh()

    def update(self) -> None:
        self.due -= time.dt
        if self.due <= 0:
            self.refresh()

    def refresh(self) -> None:
        self.due = LIVE_REFRESH_S
        runs = self.session.new_round(self.follow) if self.follow else []
        if runs:
            print(f"new round: {', '.join(r.name for r in runs)}", flush=True)
            self.view.show_runs(runs)
        before, sim = list(self.session.labels), self.session.sim
        self.session.refresh()
        for c, label in enumerate(self.session.labels):
            if label != before[c]:
                print(f"new version: {label} (car was at {sim.travelled[c]:.0f} m, {sim.v[c] * 3.6:.0f} km/h)", flush=True)
        end = max([row["minutes"] for curve in self.session.curves for row in curve] + [1.0])
        self.span.set(f"{end:.0f} min")
        self.lines.draw([(self._points(curve, end), (*tint[0][:3], 1.0))
                         for curve, tint in zip(self.session.curves, self.view.tints)])

    @staticmethod
    def _points(curve: list[dict], end: float) -> np.ndarray:
        values = np.array([(row["minutes"] / end, row["crash_rate"]) for row in curve]).reshape(-1, 2)
        return np.column_stack([style.PAD + values[:, 0] * (PANEL_W - 2 * style.PAD),
                                CHART_Y + CHART_H * (0.97 - 0.94 * values[:, 1])])

    def close(self) -> None:
        self.panel.remove()
        destroy(self)
