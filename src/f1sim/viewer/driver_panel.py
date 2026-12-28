"""The followed car's panel at the bottom: speed, gear, pedals, battery and tyres."""
from __future__ import annotations

import math

from . import style
from .timing import Row, slipstream_mark
from .widgets import Label, Meter, Panel, Shape

WIDTH, HEIGHT = 900.0, 124.0
REV_FROM, REV_TO, REV_LIGHTS = 6000.0, 12000.0, 15
BAR_X, BAR_W = 466.0, 190.0
ERS_X, TYRE_X = 690.0, 792.0
WHEELS = (("fl", 0, 0), ("fr", 1, 0), ("rl", 0, 1), ("rr", 1, 1))
# Only for the colour of the tyre pictures, which show the inside: the tread swings by up to 90 C within a lap, and a driver cannot act on that
COLD_C, WARM_C, HOT_C = 60.0, 100.0, 130.0
MARK_W, MARK_H = 268.0, 34.0


class DriverPanel(Panel):
    def __init__(self):
        super().__init__("driver", (0.5, 1.0), (-WIDTH / 2, -HEIGHT - style.EDGE + 8), (WIDTH, HEIGHT))
        shape = Shape().rect(0, 0, WIDTH, HEIGHT, style.INK, style.RADIUS)
        for x in (222, 448, 672, 776):
            shape.rect(x, 18, 1, HEIGHT - 36, style.FAINT)
        shape.node(self.root)
        self.colour = None
        self.number = Label(self.root, 34, 40, 34, "", face="bold")
        self.name = Label(self.root, 34, 74, 21, "", width=178)
        self.state = Label(self.root, 34, 99, 16, "", style.MUTED, width=178)
        self.digits = [Label(self.root, 258 + 36 * k, 54, 68, "", face="bold", align="center") for k in range(3)]
        Label(self.root, 294, 101, 16, "KM/H", style.MUTED, align="center")
        self.gear = Label(self.root, 404, 54, 54, "", face="bold", align="center")
        Label(self.root, 404, 101, 16, "GEAR", style.MUTED, align="center")
        self._bars()
        self._energy()
        self._tyres()
        self._mark()

    def _bars(self) -> None:
        lights = Shape()
        step = BAR_W / REV_LIGHTS
        for k in range(REV_LIGHTS):
            lights.rect(BAR_X + k * step, 22, step - 3, 12, style.FAINT)
        lights.node(self.root)
        self.lights = []
        for k in range(REV_LIGHTS):
            tint = style.GREEN if k < 5 else style.RED if k < 11 else style.BLUE
            self.lights.append(Shape().rect(BAR_X + k * step, 22, step - 3, 12, tint).node(self.root))
        self._lit = REV_LIGHTS
        grounds = Shape()
        for y in (54, 88):
            grounds.rect(BAR_X, y + 12, BAR_W, 7, style.FAINT)
        grounds.node(self.root)
        Label(self.root, BAR_X, 55, 16, "THROTTLE", style.MUTED)
        Label(self.root, BAR_X, 89, 16, "BRAKE", style.MUTED)
        self.throttle = Meter(self.root, BAR_X, 66, BAR_W, 7, style.GREEN)
        self.brake = Meter(self.root, BAR_X, 100, BAR_W, 7, style.RED)

    def _energy(self) -> None:
        self.drs_node, self._drs = self.root.attachNewNode("drs"), None
        Shape().rect(ERS_X, 100, 70, 7, style.FAINT).node(self.root)
        Label(self.root, ERS_X, 72, 16, "BATTERY", style.MUTED)
        self.battery_text = Label(self.root, ERS_X + 70, 90, 16, "", face="figures", align="right")
        self.battery = Meter(self.root, ERS_X, 100, 70, 7, style.AMBER)

    def _tyres(self) -> None:
        self.tyre_node, self._tyre_look = self.root.attachNewNode("tyres"), None
        self.tyre_texts = []
        for _, across, down in WHEELS:
            x, y = TYRE_X + 18 + across * 46, 36 + down * 52
            self.tyre_texts.append(Label(self.root, x, y, 16, "", style.DARK_TEXT, "figures", "center", width=26))

    def _mark(self) -> None:
        """Sits on the panel's upper edge while the car is in a slipstream."""
        self.mark = self.root.attachNewNode("slipstream")
        self.mark.setPos((WIDTH - MARK_W) / 2, MARK_H + 10, 0)
        Shape().rect(0, 0, MARK_W, MARK_H, style.BLUE, 4).node(self.mark)
        Label(self.mark, 14, MARK_H / 2, 17, "SLIPSTREAM", style.DARK_TEXT, "bold")
        self.mark_text = Label(self.mark, MARK_W - 14, MARK_H / 2, 17, "", style.DARK_TEXT, "figures", "right")
        self.mark.hide()

    def show(self, row: Row, now: dict, tints, words: str, note: tuple[str, str] = ("", "")) -> None:
        """`now`: the latest telemetry of the car. `words`: what drives it and where it is. `note`: timing.stewards_note, in place of them."""
        if tints != self.colour:
            self.colour = tints
            (body, accent) = tints
            Shape().rect(14, 20, 6, HEIGHT - 40, (*body[:3], 1)).rect(20, 20, 3, HEIGHT - 40, (*accent[:3], 1)).node(self.root)
        self.number.set(str(row.number))
        self.name.set(row.name)
        kind, text = note
        self.state.set(text or words, {"penalty": style.RED, "warning": style.AMBER}.get(kind, style.MUTED))
        speed = f"{now.get('speed', 0):.0f}".rjust(3)
        for label, digit in zip(self.digits, speed):
            label.set(digit.strip())
        self.gear.set(f"{now['gear']:.0f}" if "gear" in now else "-")
        self.throttle.set(now.get("throttle", 0) / 100)
        self.brake.set(now.get("brake", 0) / 100)
        self._show_revs(now.get("rpm", 0.0))
        self._show_energy(now)
        self._show_tyres(now, row.flat)
        mark = slipstream_mark(now)
        self.mark.show() if mark else self.mark.hide()
        if mark:
            self.mark_text.set(mark)

    def _show_revs(self, rpm: float) -> None:
        lit = int(min(max((rpm - REV_FROM) / (REV_TO - REV_FROM), 0), 1) * REV_LIGHTS)
        if lit != self._lit:
            for k, light in enumerate(self.lights):
                light.show() if k < lit else light.hide()
            self._lit = lit

    def _show_energy(self, now: dict) -> None:
        drs = "open" if now.get("drs") else "ready" if now.get("drs_allowed") else "shut"
        if drs != self._drs:
            self._drs = drs
            self.drs_node.getChildren().detach()
            ground, text = {"open": (style.GREEN, style.DARK_TEXT), "ready": (style.FAINT, style.GREEN),
                            "shut": (style.FAINT, style.MUTED)}[drs]
            Shape().rect(ERS_X, 20, 70, 32, ground, 4).node(self.drs_node)
            Label(self.drs_node, ERS_X + 35, 36, 18, "DRS", text, "bold", "center")
        charge = now.get("ers_charge")
        self.battery.set(0 if charge is None else charge / 100)
        self.battery_text.set("" if charge is None else f"{charge:.0f}%")

    def _show_tyres(self, now: dict, flat: tuple[str, ...]) -> None:
        heat = [_wheel_value(now, "tyre_core", corner) for corner, _, _ in WHEELS]
        known = [value for value in heat if value is not None]
        look = (*(None if value is None else round(value / 5) for value in heat), flat)
        if look != self._tyre_look:
            self._tyre_look = look
            self.tyre_node.getChildren().detach()
            shape = Shape()
            for value, (corner, across, down) in zip(heat, WHEELS):
                shape.rect(TYRE_X + 4 + across * 46, 16 + down * 52, 28, 40, style.RED if corner in flat else heat_colour(value), 6)
            shape.node(self.tyre_node)
        for text, value, (corner, _, _) in zip(self.tyre_texts, heat, WHEELS):
            text.set("FLAT" if corner in flat else f"{value:.0f}" if known else "")


def _wheel_value(now: dict, name: str, corner: str) -> float | None:
    """Of the wheel where the car has it, else of its axle."""
    for key in (f"{name}_{corner}", f"axle_{name}_{'front' if corner[0] == 'f' else 'rear'}"):
        if key in now and not math.isnan(now[key]):
            return now[key]
    return None


def heat_colour(celsius: float | None) -> tuple:
    """Blue while cold, green where the tyre works, red when too hot."""
    if celsius is None:
        return style.FAINT
    if celsius < WARM_C:
        return style.mix(style.BLUE, style.GREEN, min(max((celsius - COLD_C) / (WARM_C - COLD_C), 0), 1))
    return style.mix(style.GREEN, style.RED, min((celsius - WARM_C) / (HOT_C - WARM_C), 1))
