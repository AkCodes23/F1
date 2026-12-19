"""What each page of the telemetry panel shows. No graphics here; pitwall.py draws it.

A page leaves out every figure and chart whose channels the simulation does not compute. A page whose main channel
is missing is not offered.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from string import Formatter

from f1sim.sim.power_unit import ENGINE_MODES, ERS_MODES

WHITE, GREEN, RED, BLUE, AMBER = "white", "green", "red", "blue", "amber"
COMPOUND_NAMES = ("soft", "medium", "hard", "intermediate", "wet")
WORDS = {"compound": COMPOUND_NAMES, "pit_call": COMPOUND_NAMES, "engine_mode": ENGINE_MODES, "ers_mode": ERS_MODES,
         "drs": ("shut", "open"), "drs_allowed": ("no", "yes"), "in_pit": ("no", "yes")}


@dataclass(frozen=True)
class Figure:
    title: str
    pattern: str


@dataclass(frozen=True)
class Chart:
    title: str
    low: float
    high: float
    lines: tuple[tuple[str, str], ...]  # (channel, colour)
    caption: str


@dataclass(frozen=True)
class Page:
    title: str
    figures: tuple[Figure, ...]
    charts: tuple[Chart, ...]
    note: str = ""
    needs: str = ""  # the channel without which the page is not offered


def _axles(title: str, name: str, low: float, high: float, unit: str) -> Chart:
    return Chart(f"{title}: front blue, rear amber", low, high, ((f"{name}_front", BLUE), (f"{name}_rear", AMBER)),
                 f"{{{name}_front:.0f}} / {{{name}_rear:.0f}} {unit}")


def _both(title: str, name: str, form: str = ".0f", unit: str = "") -> Figure:
    return Figure(f"{title} F / R", f"{{{name}_front:{form}}} / {{{name}_rear:{form}}}{unit}")


DRIVING = (
    Chart("Speed", 0, 360, (("speed", WHITE),), "{speed:.0f} km/h"),
    Chart("Throttle / brake", 0, 100, (("throttle", GREEN), ("brake", RED)), "{throttle:.0f}% / {brake:.0f}%"),
    Chart("Steering", -100, 100, (("steer_input", AMBER),), "{steer_angle:+.1f} deg"),
    Chart("G: long / lat", -6, 6, (("long_g", BLUE), ("lat_g", AMBER)), "{long_g:+.1f} / {lat_g:+.1f} g"),
)
SIMPLE_OVERVIEW = Page("Overview", (
    Figure("Grip used", "{grip_used:.0f}%"), Figure("Grip limit", "{grip_limit:.1f} g"), Figure("Power", "{power:+.0f} W/kg"),
    Figure("Steer demand", "{steer_demand:.0f}%"), Figure("Aero grip", "{aero_grip:.1f} g"), Figure("Drag", "{drag:.2f} g"),
    Figure("Yaw rate", "{yaw_rate:+.0f} deg/s"), Figure("Left edge", "{edge_left:.1f} m"),
    Figure("Right edge", "{edge_right:.1f} m"),
), DRIVING, needs="steer_demand")
OVERVIEW = Page("Overview", (
    Figure("Gear / rpm", "{gear:.0f} / {rpm:.0f}"), Figure("Power", "{power:+.0f} W/kg"),
    Figure("Downforce", "{downforce:.1f} kN"),
    _both("Grip used", "axle_used", unit="%"), _both("Slip", "axle_slip", "+.1f"), Figure("Body slip", "{body_slip:+.1f} deg"),
    _both("Brake power", "brake_power"), Figure("Left edge", "{edge_left:.1f} m"), Figure("Right edge", "{edge_right:.1f} m"),
    Figure("Tyres", "{compound}, {tyre_laps:.0f} laps"), Figure("Fuel", "{fuel_mass:.1f} kg"),
    Figure("Battery", "{ers_charge:.0f}%"),
), DRIVING, needs="gear")
TYRES = Page("Tyres", (
    Figure("Compound", "{compound}"), Figure("Laps on set", "{tyre_laps:.0f}"), Figure("Distance on set", "{tyre_km:.1f} km"),
    _both("Surface", "axle_tyre_temp", unit=" C"), _both("Core", "axle_tyre_core", unit=" C"),
    _both("Grip left", "axle_tyre_grip", unit="%"),
    _both("Wear", "axle_tyre_wear", ".1f", "%"), _both("Graining", "axle_tyre_grain", ".1f", "%"),
    _both("Sliding heat", "tyre_power", unit=" kW"),
    _both("Load", "axle_load", ".1f", " kN"), _both("Slip", "axle_slip", "+.1f"), _both("Grip used", "axle_used", unit="%"),
), (
    _axles("Surface", "axle_tyre_temp", 20, 160, "C"), _axles("Core", "axle_tyre_core", 20, 160, "C"),
    _axles("Wear", "axle_tyre_wear", 0, 100, "%"), _axles("Grip used", "axle_used", 0, 100, "%"),
), "Per axle: single wheels and tyre pressure are not simulated", "compound")
BRAKES = Page("Brakes", (
    _both("Discs", "axle_brake_temp", unit=" C"), _both("Power", "brake_power", unit=" kW"),
    _both("Braking left", "axle_brake_bite", unit="%"),
    Figure("Bias set", "{brake_bias:.1f}% front"), Figure("Share now", "{brake_share:.1f}% front"),
    Figure("Recovered", "{ers_harvest:.0f} kW"), Figure("Pedal", "{brake:.0f}%"), Figure("Braking", "{long_g:+.1f} g"),
), (
    _axles("Discs", "axle_brake_temp", 0, 1200, "C"), _axles("Power", "brake_power", 0, 2500, "kW"),
    Chart("Pedal", 0, 100, (("brake", RED),), "{brake:.0f}%"),
    Chart("Front share while braking", 40, 80, (("brake_share", BLUE),), "{brake_share:.0f}%"),
), "Per axle: single wheels are not simulated", "axle_brake_temp_front")
ENGINE = Page("Engine and battery", (
    Figure("Engine mode", "{engine_mode}"), Figure("Battery mode", "{ers_mode}"), Figure("Gear / rpm", "{gear:.0f} / {rpm:.0f}"),
    Figure("Battery", "{ers_charge:.0f}%"), Figure("Used this lap", "{ers_used_lap:.2f} MJ"),
    Figure("Recovered this lap", "{ers_recovered_lap:.2f} MJ"),
    Figure("Motor", "{ers_deploy:+.0f} kW"), Figure("From braking", "{ers_harvest:.0f} kW"),
    Figure("From turbine", "{turbine_power:.0f} kW"),
    Figure("Fuel", "{fuel_mass:.1f} kg"), Figure("Fuel flow", "{fuel_flow:.0f} kg/h"), Figure("Car mass", "{car_mass:.0f} kg"),
    Figure("At the wheels", "{engine_power:.0f} kW"),
), (
    Chart("Battery", 0, 100, (("ers_charge", GREEN),), "{ers_charge:.0f}%"),
    Chart("Motor: + deploying, - recovering", -130, 130, (("ers_deploy", AMBER),), "{ers_deploy:+.0f} kW"),
    Chart("Power at the wheels", 0, 800, (("engine_power", WHITE),), "{engine_power:.0f} kW"),
    Chart("Engine speed", 4000, 15000, (("rpm", RED),), "{rpm:.0f} rpm"),
), "Engine temperature is not simulated", "ers_charge")
AERO = Page("Car and aero", (
    Figure("Downforce", "{downforce:.1f} kN"), Figure("Drag", "{air_drag:.1f} kN"),
    Figure("Downforce / drag", "{lift_to_drag:.1f}"),
    Figure("Aero balance", "{aero_balance:.1f}% front"), Figure("DRS", "{drs}"), _both("Axle load", "axle_load", ".1f", " kN"),
    Figure("Wings F / R", "{wing_front:+.1f} / {wing_rear:+.1f}"), Figure("Set-up grip", "{setup_grip:.1f}%"),
    _both("Ride height", "ride_height", ".1f", " mm"),
    Figure("Pitch", "{pitch:+.2f} deg"), Figure("Roll", "{roll:+.2f} deg"), Figure("Plank on road", "{plank_load:.1f} kN"),
), (
    Chart("Downforce", 0, 35, (("downforce", BLUE),), "{downforce:.1f} kN"),
    Chart("Drag", 0, 10, (("air_drag", RED),), "{air_drag:.1f} kN"),
    Chart("Aero balance", 30, 60, (("aero_balance", AMBER),), "{aero_balance:.1f}%"),
    _axles("Ride height", "ride_height", 0, 120, "mm"),
), needs="downforce")
WEATHER = Page("Track and weather", (
    Figure("Air", "{air_temp:.0f} C"), Figure("Road", "{road_temp:.0f} C"), Figure("Rain", "{rain:.1f} mm/h"),
    Figure("Wind", "{wind_speed:.0f} km/h"), Figure("Headwind", "{headwind:+.0f} km/h"),
    Figure("Crosswind", "{crosswind:+.0f} km/h"),
    Figure("Water here", "{track_water:.2f} mm"), Figure("Track grip here", "{surface_grip:.0f}%"),
), (
    Chart("Track grip under the car", 0, 110, (("surface_grip", GREEN),), "{surface_grip:.0f}%"),
    Chart("Water under the car", 0, 3, (("track_water", BLUE),), "{track_water:.2f} mm"),
    Chart("Headwind", -60, 60, (("headwind", WHITE),), "{headwind:+.0f} km/h"),
), "The car feels headwind, not crosswind", "rain")
RACE = Page("Race", (
    Figure("Position", "{position:.0f}"), Figure("Gap ahead", "{gap_ahead:.2f} s"), Figure("Gap behind", "{gap_behind:.2f} s"),
    Figure("To the leader", "{gap_leader:.1f} s"), Figure("Laps to go", "{laps_to_go:.0f}"),
    Figure("DRS allowed", "{drs_allowed}"),
    Figure("Slipstream", "-{tow:.0f}% drag"), Figure("Dirty air", "-{dirty_air:.0f}% downforce"),
    Figure("Passes / contacts", "{passes:.0f} / {contacts:.0f}"),
    Figure("Pit stops", "{pit_stops:.0f}"), Figure("In pit lane", "{in_pit}"), Figure("Will stop for", "{pit_call}"),
    Figure("Tyres", "{compound}, {tyre_laps:.0f} laps"), Figure("Saving fuel", "{fuel_saving:.0f}%"),
    Figure("Saving tyres", "{tyre_saving:.0f}%"),
), (
    Chart("Gap ahead", 0, 5, (("gap_ahead", WHITE),), "{gap_ahead:.2f} s"),
    Chart("Gap behind", 0, 5, (("gap_behind", AMBER),), "{gap_behind:.2f} s"),
    Chart("Slipstream / dirty air", 0, 50, (("tow", GREEN), ("dirty_air", RED)), "{tow:.0f}% / {dirty_air:.0f}%"),
    Chart("Speed", 0, 360, (("speed", WHITE),), "{speed:.0f} km/h"),
), "Gaps are estimates from distance and speed", "position")
ALL = (SIMPLE_OVERVIEW, OVERVIEW, TYRES, BRAKES, ENGINE, AERO, WEATHER, RACE)


def pages(channels) -> tuple[Page, ...]:
    """The pages for these telemetry channels, each with only what is computed."""
    have = {ch.name for ch in channels if ch.modelled}
    return tuple(_trimmed(page, have) for page in ALL if page.needs in have)


def _trimmed(page: Page, have: set[str]) -> Page:
    return Page(page.title, tuple(f for f in page.figures if _fields(f.pattern) <= have),
                tuple(c for c in page.charts if {name for name, _ in c.lines} | _fields(c.caption) <= have),
                page.note, page.needs)


def _fields(pattern: str) -> set[str]:
    return {name for _, name, _, _ in Formatter().parse(pattern) if name}


def fill(pattern: str, now: dict) -> str:
    """`pattern` with the latest values: codes as words, and a dash for what is not known at the moment."""
    words = {name: "-" if math.isnan(now[name]) else names[int(now[name])] for name, names in WORDS.items() if name in now}
    return pattern.format(**{**now, **words}).replace("+nan", "-").replace("nan", "-")
