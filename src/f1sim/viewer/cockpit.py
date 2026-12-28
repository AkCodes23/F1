"""The steering wheel at the bottom of the picture, in place of driver_panel.py. It turns as the driver steers; its display stands
still, so that it can be read in every bend. On the display is what a driver reads there, all from the car's telemetry: rev lights,
flag lamps, gear, speed, time against the best lap, lap and place, brake balance, battery and its mode, DRS and the pit lane. Beside
the wheel: what the stewards say, pedals, power of the electric motor, and the tyres.

[E] ten degrees of the steering wheel for each degree of the front wheels: teams do not publish it.
[M] the cars of the simulation change up between 11,700 and 11,900 rpm (6 cars, 110 s of Spielberg), so the lights are full there.
"""
from __future__ import annotations

import math

from . import style
from .driver_panel import WHEELS, _wheel_value, heat_colour
from .timing import Row, slipstream_mark
from .widgets import Label, Meter, Panel, Shape

WIDTH, HEIGHT, BAR_H = 940.0, 256.0, 132.0
RATIO, MOST_TURN = 10.0, 200.0
FIRST_LIGHT, SHIFT_RPM, LIGHTS = 9500.0, 11_700.0, 15
MIDDLE, HUB_Y, RADIUS, RIM = WIDTH / 2, 128.0, 126.0, 26.0
SHELL, GRIP, SCREEN = (0.13, 0.14, 0.17, 1.0), (0.24, 0.255, 0.30, 1.0), (0.01, 0.012, 0.02, 1.0)
KNOBS = ((-62, 78, style.RED), (62, 78, style.GREEN), (-36, 86, style.BLUE), (36, 86, style.AMBER))
SCREEN_W, SCREEN_H = 196.0, 142.0      # the display, in dp
LEFT, RIGHT, TYRE_X = 26.0, 628.0, 842.0
WORN_FROM = 40.0                   # % of a tyre's wear from which its figure is amber, and from twice that red [E]
MODES = {"race": "RACE", "deploy": "PUSH", "harvest": "CHARGE"}
LAMPS = {"red": style.RED, "yellow": style.AMBER, "blue": style.BLUE, "": style.FAINT}
RED_FLAG = 6                       # of the telemetry's race_control, whose other states above zero are all yellow


def lights_lit(rpm: float) -> int:
    """How many of the rev lights are on."""
    share = (rpm - FIRST_LIGHT) / (SHIFT_RPM - FIRST_LIGHT)
    return int(min(max(share, 0.0), 1.0) * LIGHTS + 1e-9)


def wheel_turn(steer: float) -> float:
    """Degrees that the steering wheel is turned, + clockwise, from the angle of the front wheels in rad, + to the left."""
    return float(min(max(-math.degrees(steer) * RATIO, -MOST_TURN), MOST_TURN))


def flag_lamp(now: dict) -> str:
    """The colour of the marshals' lamps on the display, from telemetry."""
    state = now.get("race_control", 0)
    if state == RED_FLAG:
        return "red"
    if now.get("flag", 0) > 0 or 0 < state < RED_FLAG:
        return "yellow"
    return "blue" if now.get("blue_flag", 0) else ""


class Cockpit(Panel):
    def __init__(self, laps: int | None = None):
        """`laps`: of the race, for the lap counter."""
        self.laps = laps
        super().__init__("cockpit", (0.5, 1.0), (-WIDTH / 2, -HEIGHT - style.EDGE + 8), (WIDTH, HEIGHT))
        ground = Shape().rect(0, HEIGHT - BAR_H, WIDTH, BAR_H, style.INK, style.RADIUS)
        ground.rect(TYRE_X - 22, HEIGHT - BAR_H + 18, 1, BAR_H - 36, style.FAINT)
        ground.node(self.root)
        self.top = HEIGHT - BAR_H
        self.colour, self._look, self._sign, self._turned, self._lamp = None, None, None, None, None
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
        self.note = Label(self.root, LEFT + 18, y + 98, 17, "", face="bold", width=270)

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
        Label(self.root, x, y + 30, 14, "MOTOR", style.MUTED)
        self.motor = Label(self.root, x + 108, y + 52, 20, "", face="figures", align="right")
        Label(self.root, x, y + 84, 14, "ENERGY USED", style.MUTED)
        self.used = Label(self.root, x + 108, y + 106, 18, "", face="figures", align="right")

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
        for way in (-1, 1):  # the grips, with a lighter outer edge
            shape.arc(0, 0, RADIUS, RADIUS - RIM, 90 * way - 44, 90 * way + 40, GRIP)
            shape.arc(0, 0, RADIUS, RADIUS - 4, 90 * way - 44, 90 * way + 40, (0.42, 0.44, 0.50, 1.0))
        for way in (-1, 1):
            shape.rect(92 * way - 16, -38, 32, 66, GRIP, 5)
        shape.polygon([(-88, -86), (88, -86), (96, -60), (92, 48), (64, 98), (-64, 98), (-92, 48), (-96, -60)], SHELL)
        for x, y, tint in KNOBS:
            shape.disc(x, y, 8.5, SCREEN).disc(x, y, 6, style.mix(tint, SHELL, 0.25))
        shape.rect(-4, -97, 8, 13, style.RED, 2)  # the mark at the top, to see how far it is turned
        shape.node(self.wheel)
        self._display()

    def _display(self) -> None:
        """Middle of the wheel at (0, 0)."""
        hub = self.hub = self.root.attachNewNode("display")
        hub.setPos(MIDDLE, -HUB_Y, 0)
        half, top = SCREEN_W / 2, -SCREEN_H / 2 - 4
        ground = Shape().rect(-half - 3, top - 3, SCREEN_W + 6, SCREEN_H + 6, (0.30, 0.32, 0.37, 1.0), 8).rect(-half, top, SCREEN_W, SCREEN_H, SCREEN, 6)
        step, y = (SCREEN_W - 16) / LIGHTS, top + 7
        for k in range(LIGHTS):
            ground.rect(-half + 8 + k * step, y, step - 2.5, 9, style.FAINT, 2)
        ground.rect(-half + 8, top + 100, SCREEN_W - 16, 1, style.FAINT).rect(-half + 16, top + 132, SCREEN_W - 32, 5, style.FAINT)
        ground.node(hub)
        self.lights = [Shape().rect(-half + 8 + k * step, y, step - 2.5, 9, style.GREEN if k < 5 else style.RED if k < 10 else style.BLUE, 2).node(hub)
                       for k in range(LIGHTS)]
        self._lit = LIGHTS
        self.lamp_node, self.sign_node = hub.attachNewNode("lamps"), hub.attachNewNode("sign")
        left, right = -56.0, 56.0
        self.speed = Label(hub, left, top + 38, 27, "", face="figures", align="center", width=62)
        Label(hub, left, top + 56, 10, "KM/H", style.MUTED, align="center")
        self.gear = Label(hub, 0, top + 45, 52, "", face="bold", align="center")
        self.delta = Label(hub, right, top + 38, 21, "", face="figures", align="center", width=60)
        Label(hub, right, top + 56, 10, "TO BEST", style.MUTED, align="center")
        self.lap = Label(hub, left, top + 78, 15, "", face="bold", align="center", width=62)
        self.place = Label(hub, right, top + 78, 15, "", face="bold", align="center", width=60)
        cells = []
        for x, name in ((-62, "BALANCE"), (0, "BATTERY"), (62, "MODE")):
            Label(hub, x, top + 108, 9.5, name, style.MUTED, align="center")
            cells.append(Label(hub, x, top + 121, 14, "", face="bold", align="center", width=58))
        self.balance, self.charge, self.mode = cells
        self.battery = Meter(hub, -half + 16, top + 132, SCREEN_W - 32, 5, style.AMBER)

    # ---------------------------------------------------------------- what they show

    def show(self, row: Row, now: dict, tints, words: str, note: tuple[str, str] = ("", "")) -> None:
        """As DriverPanel.show. `note`: timing.stewards_note."""
        if tints != self.colour:
            self.colour, (body, accent) = tints, tints
            Shape().rect(14, self.top + 16, 6, BAR_H - 32, (*body[:3], 1)).rect(20, self.top + 16, 3, BAR_H - 32, (*accent[:3], 1)).node(self.root)
        mark = slipstream_mark(now)
        self.number.set(str(row.number))
        self.name.set(row.name)
        self.state.set(f"Slipstream {mark}" if mark else words, style.BLUE if mark else style.MUTED)
        kind, text = note
        self.note.set(text, style.RED if kind == "penalty" else style.AMBER)
        delta = now.get("delta", math.nan)
        known = math.isfinite(delta)
        self.delta.set(f"{delta:+.2f}" if known else "-", style.MUTED if not known else style.GREEN if delta <= 0 else style.RED)
        lap = max(int(now.get("lap", 1)), 1)
        self.lap.set(f"L {min(lap, self.laps)}/{self.laps}" if self.laps else f"L {lap}")
        self.place.set(f"P {row.place}" if row.place else "")
        self.gear.set(f"{now['gear']:.0f}" if "gear" in now else "-")
        self.speed.set(f"{now.get('speed', 0):.0f}")
        self.throttle.set(now.get("throttle", 0) / 100)
        self.brake.set(now.get("brake", 0) / 100)
        self._show_lights(now.get("rpm", 0.0))
        self._show_lamps(flag_lamp(now))
        self._show_sign("PIT LIMITER" if now.get("in_pit") else "DRS" if now.get("drs") else "DRS READY" if now.get("drs_allowed") else "")
        self._show_energy(now)
        self._show_tyres(row, now)

    def turn(self, steer: float) -> None:
        """Every frame, between two steps of the simulation too."""
        turned = round(wheel_turn(steer), 1)
        if turned != self._turned:
            self._turned = turned
            self.wheel.setR(turned)

    def _show_lights(self, rpm: float) -> None:
        lit = lights_lit(rpm)
        if lit != self._lit:
            for k, light in enumerate(self.lights):
                light.show() if k < lit else light.hide()
            self._lit = lit

    def _show_lamps(self, flag: str) -> None:
        if flag == self._lamp:
            return
        self._lamp = flag
        self.lamp_node.getChildren().detach()
        shape = Shape()
        for way in (-1, 1):
            for k in range(3):
                shape.rect(way * (SCREEN_W / 2 - 7) - 3.5, -48 + 23 * k, 7, 18, LAMPS[flag], 2)
        shape.node(self.lamp_node)

    def _show_sign(self, text: str) -> None:
        """Under the gear: the flap of the rear wing, or the speed limit of the pit lane."""
        if text == self._sign:
            return
        self._sign = text
        self.sign_node.getChildren().detach()
        if text:
            ground, ink = {"DRS": (style.GREEN, style.DARK_TEXT), "DRS READY": (style.FAINT, style.GREEN)}.get(text, (style.BLUE, style.DARK_TEXT))
            Shape().rect(-26, -6, 52, 16, ground, 3).node(self.sign_node)
            Label(self.sign_node, 0, 2, 11, text, ink, "bold", "center", width=48)

    def _show_energy(self, now: dict) -> None:
        charge, motor, used = now.get("ers_charge"), now.get("ers_deploy", 0.0), now.get("ers_used_lap")
        self.battery.set(0 if charge is None else charge / 100)
        self.charge.set("-" if charge is None else f"{charge:.0f}%")
        self.motor.set("-" if charge is None else f"{motor:+.0f} kW", style.AMBER if motor > 1 else style.GREEN if motor < -1 else style.MUTED)
        self.used.set("-" if used is None else f"{used:.1f} MJ")
        self.mode.set(MODES.get(ers_mode(now), ers_mode(now).upper() or "-"))
        balance = now.get("brake_bias", math.nan)
        self.balance.set(f"{balance:.1f}" if math.isfinite(balance) else "-")

    def _show_tyres(self, row: Row, now: dict) -> None:
        heat = [_wheel_value(now, "tyre_temp", corner) for corner, _, _ in WHEELS]
        wear = [_wheel_value(now, "tyre_wear", corner) for corner, _, _ in WHEELS]
        look = (*(None if value is None else round(value / 5) for value in heat), row.flat)
        if look != self._look:
            self._look = look
            self.tyre_node.getChildren().detach()
            shape = Shape()
            for value, (corner, across, down) in zip(heat, WHEELS):
                shape.rect(TYRE_X + across * 52, self.top + 12 + down * 46, 36, 20, style.RED if corner in row.flat else heat_colour(value), 5)
            shape.node(self.tyre_node)
        for (hot, worn), degrees, gone, (corner, _, _) in zip(self.tyre_texts, heat, wear, WHEELS):
            if corner in row.flat:
                hot.set("FLAT")
                worn.set("")
                continue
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
