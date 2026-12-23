"""Every key of the race window, once: `press` does what a key is for, and the list on screen is made from the same table.

A key that is added here works and is explained; one that is not here does nothing. The keys that are held to drive are
those of driving.py. No graphics library here.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

from .driving import BRAKE_PEDAL, GAS_PEDAL, KEYS as HELD, STICK

DRIVING, RACE, VIEW, SCREENS, WINDOW = GROUPS = ("Driving", "The race", "View", "Panels", "Window")
PAGE_KEYS = "1234567890"
NAMES = {"up arrow": "Up", "down arrow": "Down", "left arrow": "Left", "right arrow": "Right", "left mouse down": "Click",
         "escape": "Esc", STICK: "Left stick", GAS_PEDAL: "Right trigger", BRAKE_PEDAL: "Left trigger"}


class Key(NamedTuple):
    codes: tuple[str, ...]                 # as ursina calls them
    does: str
    group: str
    press: Callable | None                 # called with the RaceView and the code; None where the library or the driving takes it
    when: Callable = lambda view: True     # is it of any use in this window now?
    shown: str = ""                        # in place of the names of the codes

    @property
    def name(self) -> str:
        return self.shown or " or ".join(NAMES.get(code, code.capitalize()) for code in self.codes)


def _drives(view) -> bool:
    return view.player is not None


def _in_race(view) -> bool:
    return hasattr(view.session, "take_over")


def _stops(view) -> bool:
    return _drives(view) and hasattr(view.session, "pit_request")


def _pads(view) -> bool:
    """Only races read a gamepad."""
    return _drives(view) and _in_race(view)


KEYS: tuple[Key, ...] = (
    Key(HELD["throttle"], "throttle", DRIVING, None, _drives),
    Key(HELD["brake"], "brake", DRIVING, None, _drives),
    Key(HELD["left"], "steer left", DRIVING, None, _drives),
    Key(HELD["right"], "steer right", DRIVING, None, _drives),
    Key((STICK,), "steer with a gamepad", DRIVING, None, _pads),
    Key((GAS_PEDAL, BRAKE_PEDAL), "drive and brake", DRIVING, None, _pads, "Triggers"),
    Key(("g",), "drive the car you follow, or give it back", DRIVING, lambda view, _: view.take_wheel(), _in_race),
    Key(("b",), "call for new tyres, or take it back", DRIVING, lambda view, _: view.box(), _stops),
    Key(("e",), "battery: last the race, full power, recharge", DRIVING, lambda view, _: view.next_battery_mode(), _stops),
    Key(("k",), "show the last pit stop again, then earlier ones", RACE, lambda view, _: view.replay_stop(), _in_race),
    Key(("v",), "choose the weather", RACE, lambda view, _: view.hud.toggle_weather(), _in_race),
    Key(("r",), "start again, or the next race", RACE, lambda view, _: view.restart()),
    Key(("-",), "slower", RACE, lambda view, _: view.play.slower()),
    Key(("+", "="), "faster", RACE, lambda view, _: view.play.faster()),
    Key(("left mouse down",), "on a car or its row: see it from on board", VIEW, lambda view, _: view.click_pointer()),
    Key(("tab",), "next car", VIEW, lambda view, _: view.follow_next()),
    Key(("c",), "on board, chase or trackside view", VIEW, lambda view, _: view.next_view()),
    Key(("l",), "racing line and braking points", VIEW, lambda view, _: view.toggle_guides()),
    Key(("i",), "steering wheel, or the short panel", SCREENS, lambda view, _: view.hud.swap_instruments()),
    Key(("o",), "track map", SCREENS, lambda view, _: view.toggle_map()),
    Key(("t",), "telemetry", SCREENS, lambda view, _: view.toggle_telemetry()),
    Key(("p",), "next page of the telemetry", SCREENS, lambda view, _: view.turn_page(None)),
    Key(tuple(PAGE_KEYS), "a page of the telemetry", SCREENS, lambda view, code: view.turn_page(PAGE_KEYS.index(code)), shown="1 to 0"),
    Key(("h",), "this list", SCREENS, lambda view, _: view.toggle_help()),
    Key(("n",), "sound off, or on again", WINDOW, lambda view, _: view.set_sound(0)),
    Key(("[",), "softer", WINDOW, lambda view, _: view.set_sound(-1)),
    Key(("]",), "louder", WINDOW, lambda view, _: view.set_sound(1)),
    Key(("m",), "choose a circuit", WINDOW, lambda view, _: view.toggle_menu()),
    Key((",",), "previous circuit", WINDOW, lambda view, _: view.move_by(-1)),
    Key((".",), "next circuit", WINDOW, lambda view, _: view.move_by(1)),
    Key(("f11",), "full screen", WINDOW, None),
    Key(("escape",), "close what is open, or quit", WINDOW, lambda view, _: view.escape()),
)


def press(view, code: str) -> bool:
    """Do what this key is for. False if it is for nothing here."""
    key = next((key for key in KEYS if code in key.codes and key.press and key.when(view)), None)
    if key is None:
        return False
    key.press(view, code)
    return True


def listed(view) -> dict[str, list[tuple[str, str]]]:
    """(key, what it does) under each heading, only those that do something in this window now."""
    found = {group: [(key.name, key.does) for key in KEYS if key.group == group and key.when(view)] for group in GROUPS}
    return {group: rows for group, rows in found.items() if rows}
