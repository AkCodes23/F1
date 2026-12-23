"""The steering wheel at the bottom of the picture, in place of driver_panel.py: it turns as the driver steers, with rev lights
and gear on it, pedals, battery and tyres beside it, and how the lap compares with the best one.

[E] ten degrees of the steering wheel for each degree of the front wheels: teams do not publish it.
[M] the cars of the simulation change up between 11,700 and 11,900 rpm (6 cars, 110 s of Spielberg), so the lights are full there.
"""
from __future__ import annotations

import math

from . import style
from .driver_panel import WHEELS, _wheel_value, heat_colour
from .timing import Row, slipstream_mark
from .widgets import Label, Meter, Panel, Shape

WIDTH, HEIGHT, BAR_H = 940.0, 236.0, 132.0
RATIO, MOST_TURN = 10.0, 200.0
FIRST_LIGHT, SHIFT_RPM, LIGHTS = 9500.0, 11_700.0, 15
MIDDLE, HUB_Y, RADIUS, RIM = WIDTH / 2, 118.0, 112.0, 26.0
SHELL, GRIP, SCREEN = (0.13, 0.14, 0.17, 1.0), (0.05, 0.055, 0.07, 1.0), (0.01, 0.012, 0.02, 1.0)
KNOBS = ((-62, -14, style.RED), (62, -14, style.GREEN), (-64, 12, style.BLUE), (64, 12, style.AMBER), (-46, 40, style.PURPLE), (46, 40, style.PAPER))
LEFT, RIGHT, TYRE_X = 26.0, 618.0, 838.0
DELTA_FULL_S, DELTA_W = 1.0, 236.0
WORN_FROM = 40.0                   # % of a tyre's wear from which its figure is amber, and from twice that red [E]
MODES = {"race": "RACE", "deploy": "FULL POWER", "harvest": "RECHARGE"}


def lights_lit(rpm: float) -> int:
    """How many of the rev lights are on."""
    share = (rpm - FIRST_LIGHT) / (SHIFT_RPM - FIRST_LIGHT)
    return int(min(max(share, 0.0), 1.0) * LIGHTS + 1e-9)


def wheel_turn(steer: float) -> float:
    """Degrees that the steering wheel is turned, + clockwise, from the angle of the front wheels in rad, + to the left."""
    return float(min(max(-math.degrees(steer) * RATIO, -MOST_TURN), MOST_TURN))


class Cockpit(Panel):
    def __init__(self):
        super().__init__("cockpit", (0.5, 1.0), (-WIDTH / 2, -HEIGHT - style.EDGE + 8), (WIDTH, HEIGHT))
        ground = Shape().rect(0, HEIGHT - BAR_H, WIDTH, BAR_H, style.INK, style.RADIUS)
        for x in (TYRE_X - 22,):
            ground.rect(x, HEIGHT - BAR_H + 18, 1, BAR_H - 36, style.FAINT)
        ground.node(self.root)
        self.top = HEIGHT - BAR_H
        self.colour, self._look, self._drs, self._turned = None, None, None, None
        self._driver()
        self._pedals()
        self._energy()
        self._tyres()
        self._wheel()
        self.visible = False

    def covers(self, x: float, y: float) -> bool:
        """Beside the wheel the picture above the bar can be clicked."""
        return super().covers(x, y) and (y - self.y >= self.top or math.hypot(x - self.x - MIDDLE, y - self.y - HUB_Y) <= RADIUS)

    # ---------------------------------------------------------------- parts

    def _driver(self) -> None:
        y = self.top
        self.number = Label(self.root, LEFT + 18, y + 30, 32, "", face="bold")
        self.name = Label(self.root, LEFT + 78, y + 30, 21, "", width=200)
        self.state = Label(self.root, LEFT + 18, y + 60, 16, "", style.MUTED, width=270)
        Label(self.root, LEFT + 18, y + 90, 15, "TO BEST LAP", style.MUTED)
        self.delta = Label(self.root, LEFT + 18 + DELTA_W, y + 89, 22, "", face="figures", align="right")
        Shape().rect(LEFT + 18, y + 110, DELTA_W, 7, style.FAINT).node(self.root)
        self.slower = Meter(self.root, LEFT + 18 + DELTA_W / 2, y + 110, DELTA_W / 2, 7, style.RED)
        self.quicker = Meter(self.root, LEFT + 18 + DELTA_W / 2, y + 110, -DELTA_W / 2, 7, style.GREEN)

    def _pedals(self) -> None:
        y, ground = self.top, Shape()
        for x, letter in ((RIGHT, "BRK"), (RIGHT + 36, "THR")):
            ground.rect(x, y + 18, 22, 78, style.FAINT, 3)
            Label(self.root, x + 11, y + 112, 13, letter, style.MUTED, align="center")
        ground.node(self.root)
        self.brake = _Column(self.root, RIGHT, y + 18, 22, 78, style.RED)
        self.throttle = _Column(self.root, RIGHT + 36, y + 18, 22, 78, style.GREEN)

    def _energy(self) -> None:
        x, y = RIGHT + 78, self.top
        self.drs_node = self.root.attachNewNode("drs")
        Label(self.root, x, y + 62, 14, "ERS", style.MUTED)
        self.charge = Label(self.root, x + 108, y + 62, 18, "", face="figures", align="right")
        Shape().rect(x, y + 76, 108, 8, style.FAINT).node(self.root)
        self.battery = Meter(self.root, x, y + 76, 108, 8, style.AMBER)
        self.motor = Label(self.root, x + 108, y + 99, 15, "", face="figures", align="right")
        self.mode = Label(self.root, x, y + 117, 13, "", style.MUTED, width=108)

    def _tyres(self) -> None:
        self.tyre_node = self.root.attachNewNode("tyres")
        self.tyre_texts = []
        for _, across, down in WHEELS:
            x, y = TYRE_X + 18 + across * 52, self.top + 22 + down * 46
            self.tyre_texts.append((Label(self.root, x, y, 15, "", style.DARK_TEXT, "figures", "center", width=34),
                                    Label(self.root, x, y + 20, 13, "", style.MUTED, "figures", "center", width=42)))
        self.compound = Label(self.root, TYRE_X + 44, self.top + 117, 14, "", style.PAPER, align="center", width=100)

    def _wheel(self) -> None:
        self.wheel = self.root.attachNewNode("wheel")
        self.wheel.setPos(MIDDLE, -HUB_Y, 0)
        shape = Shape()
        for way in (-1, 1):  # the grips, thicker in the middle, and the bridges to the body
            shape.arc(0, 0, RADIUS, RADIUS - RIM, way * 48, way * 132, GRIP) if way > 0 else shape.arc(0, 0, RADIUS, RADIUS - RIM, 228, 312, GRIP)
            shape.arc(0, 0, RADIUS, RADIUS - 4, 90 * way - 30, 90 * way + 30, (0.30, 0.32, 0.37, 1.0))
        shape.polygon([(-84, -76), (84, -76), (96, -50), (92, 46), (62, 84), (-62, 84), (-92, 46), (-96, -50)], SHELL)
        shape.rect(-72, -66, 144, 14, SCREEN, 3)
        for x, y, tint in KNOBS:
            shape.disc(x * 1.2, y, 8.5, SCREEN).disc(x * 1.2, y, 6, style.mix(tint, SHELL, 0.25))
        shape.rect(-3, -RADIUS + 16, 6, 14, style.RED)  # the mark at the top, to see how far it is turned
        shape.node(self.wheel)
        step = 140 / LIGHTS
        for k in range(LIGHTS):
            Shape().rect(-70 + k * step, -63, step - 2.5, 8, style.FAINT, 2).node(self.wheel)
        self.lights = [Shape().rect(-70 + k * step, -63, step - 2.5, 8, style.GREEN if k < 5 else style.RED if k < 10 else style.BLUE, 2).node(self.wheel)
                       for k in range(LIGHTS)]
        self._lit = LIGHTS
        hub = self.root.attachNewNode("hub")  # does not turn, so it can be read in every bend
        hub.setPos(MIDDLE, -HUB_Y - 8, 0)
        Shape().disc(0, 0, 50, (0.30, 0.32, 0.37, 1.0), 40).disc(0, 0, 48, SCREEN, 40).node(hub)
        self.gear = Label(hub, 0, -13, 56, "", face="bold", align="center")
        self.speed = Label(hub, 0, 22, 23, "", face="figures", align="center")
        Label(hub, 0, 38, 10, "KM/H", style.MUTED, align="center")

    # ---------------------------------------------------------------- what they show

    def show(self, row: Row, now: dict, tints, words: str) -> None:
        """As DriverPanel.show."""
        if tints != self.colour:
            self.colour, (body, accent) = tints, tints
            Shape().rect(14, self.top + 16, 6, BAR_H - 32, (*body[:3], 1)).rect(20, self.top + 16, 3, BAR_H - 32, (*accent[:3], 1)).node(self.root)
        mark = slipstream_mark(now)
        self.number.set(str(row.number))
        self.name.set(row.name)
        self.state.set(f"Slipstream {mark}" if mark else words, style.BLUE if mark else style.MUTED)
        self._show_delta(now.get("delta", math.nan))
        self.gear.set(f"{now['gear']:.0f}" if "gear" in now else "-")
        self.speed.set(f"{now.get('speed', 0):.0f}")
        self.throttle.set(now.get("throttle", 0) / 100)
        self.brake.set(now.get("brake", 0) / 100)
        self._show_lights(now.get("rpm", 0.0))
        self._show_energy(now)
        self._show_tyres(row, now)

    def turn(self, steer: float) -> None:
        """Every frame, between two steps of the simulation too."""
        turned = round(wheel_turn(steer), 1)
        if turned != self._turned:
            self._turned = turned
            self.wheel.setR(turned)

    def _show_delta(self, seconds: float) -> None:
        known = math.isfinite(seconds)
        self.delta.set(f"{seconds:+.2f}" if known else "-", style.MUTED if not known else style.GREEN if seconds <= 0 else style.RED)
        self.slower.set(seconds / DELTA_FULL_S if known else 0)
        self.quicker.set(-seconds / DELTA_FULL_S if known else 0)

    def _show_lights(self, rpm: float) -> None:
        lit = lights_lit(rpm)
        if lit != self._lit:
            for k, light in enumerate(self.lights):
                light.show() if k < lit else light.hide()
            self._lit = lit

    def _show_energy(self, now: dict) -> None:
        drs = "open" if now.get("drs") else "ready" if now.get("drs_allowed") else "shut"
        if drs != self._drs:
            self._drs = drs
            self.drs_node.getChildren().detach()
            ground, text = {"open": (style.GREEN, style.DARK_TEXT), "ready": (style.FAINT, style.GREEN), "shut": (style.FAINT, style.MUTED)}[drs]
            x = RIGHT + 78
            Shape().rect(x, self.top + 18, 108, 26, ground, 4).node(self.drs_node)
            Label(self.drs_node, x + 54, self.top + 31, 16, f"DRS {drs}".upper(), text, "bold", "center")
        charge, motor = now.get("ers_charge"), now.get("ers_deploy", 0.0)
        self.battery.set(0 if charge is None else charge / 100)
        self.charge.set("" if charge is None else f"{charge:.0f}%")
        self.motor.set("" if charge is None else f"{motor:+.0f} kW", style.AMBER if motor > 1 else style.GREEN if motor < -1 else style.MUTED)
        self.mode.set(MODES.get(ers_mode(now), ers_mode(now).upper()))

    def _show_tyres(self, row: Row, now: dict) -> None:
        heat = [_wheel_value(now, "tyre_temp", corner) for corner, _, _ in WHEELS]
        wear = [_wheel_value(now, "tyre_wear", corner) for corner, _, _ in WHEELS]
        look = tuple(None if value is None else round(value / 5) for value in heat)
        if look != self._look:
            self._look = look
            self.tyre_node.getChildren().detach()
            shape = Shape()
            for value, (_, across, down) in zip(heat, WHEELS):
                shape.rect(TYRE_X + across * 52, self.top + 12 + down * 46, 36, 20, heat_colour(value), 5)
            shape.node(self.tyre_node)
        for (hot, worn), degrees, gone in zip(self.tyre_texts, heat, wear):
            hot.set("" if degrees is None else f"{degrees:.0f}")
            worn.set("" if gone is None else f"{gone:.0f}% worn", style.MUTED if gone is None or gone < WORN_FROM else style.AMBER if gone < 2 * WORN_FROM else style.RED)
        letter, tint = style.TYRES.get(row.tyre, ("", style.PAPER))
        self.compound.set(f"{row.tyre.upper()}, {row.age} LAPS" if letter else "", tint)


class _Column(Meter):
    """A bar that fills from below."""

    def __init__(self, parent, x, y, w, h, tint):
        self.path = Shape().rect(0, -h, w, h, tint, 3).node(parent)
        self.path.setPos(x, -y - h, 0)
        self.share = None
        self.set(0.0)

    def set(self, share: float) -> None:
        share = min(max(share, 0.0), 1.0)
        if share != self.share:
            self.share = share
            self.path.setSy(max(share, 1e-4))


def ers_mode(now: dict) -> str:
    """The name of the battery mode in telemetry, empty without one."""
    from .pages import ERS_MODES
    code = now.get("ers_mode", math.nan)
    return ERS_MODES[int(code)] if math.isfinite(code) else ""
