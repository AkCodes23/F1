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
         "drs": ("shut", "open"), "drs_allowed": ("no", "yes"), "in_pit": ("no", "yes"),
         "failure": ("none", "engine", "gearbox", "brakes", "hydraulics", "suspension", "crash damage"), "car_stopped": ("no", "yes"),
         "flag": ("green", "yellow", "double yellow"), "blue_flag": ("no", "yes"),
         "override": ("off", "on"),
         "race_control": ("green", "VSC", "VSC ending", "safety car", "safety car in this lap", "restart", "red flag", "formation lap")}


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
    short: str = ""  # for its tab, where the title is too long
    lacking: tuple[str, str] = ("", "")  # (channel, the note for a simulation without it)

    @property
    def tab(self) -> str:
        return self.short or self.title


def _axles(title: str, name: str, low: float, high: float, unit: str) -> Chart:
    return Chart(f"{title}: front blue, rear amber", low, high, ((f"{name}_front", BLUE), (f"{name}_rear", AMBER)),
                 f"{{{name}_front:.0f}} / {{{name}_rear:.0f}} {unit}")


def _both(title: str, name: str, form: str = ".0f", unit: str = "") -> Figure:
    return Figure(f"{title} F / R", f"{{{name}_front:{form}}} / {{{name}_rear:{form}}}{unit}")


def _four(title: str, name: str, form: str = ".0f", unit: str = "") -> Figure:
    return Figure(f"{title} FL FR RL RR", " ".join(f"{{{name}_{c}:{form}}}" for c in ("fl", "fr", "rl", "rr")) + unit)


def _sides(title: str, name: str, axle: str, low: float, high: float, unit: str) -> Chart:
    left, right = f"{name}_{axle}l", f"{name}_{axle}r"
    return Chart(f"{title}: left blue, right amber", low, high, ((left, BLUE), (right, AMBER)),
                 f"{{{left}:.0f}} / {{{right}:.0f}} {unit}")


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
), "Per axle: the Wheels page shows single tyres", "compound")
WHEELS = Page("Wheels", (
    _four("Surface", "tyre_temp", unit=" C"), _four("Inside", "tyre_core", unit=" C"), _four("Wear", "tyre_wear", ".1f", "%"),
    _four("Psi", "tyre_pressure", ".1f"), _four("Load", "tyre_load", ".1f", " kN"),
    _four("Kerb strike", "kerb_strike", ".1f", " kN"), Figure("Roll taken in front", "{roll_front:.0f}%"),
    _four("Flat spots", "flat_spot", unit="%"), Figure("Shaking", "{flat_shake:.1f} g"),
    Figure("Wheels locked now", "{wheels_locked:.0f}"),
), (
    _sides("Front surface", "tyre_temp", "f", 20, 160, "C"), _sides("Rear surface", "tyre_temp", "r", 20, 160, "C"),
    _sides("Front load", "tyre_load", "f", 0, 15, "kN"), _sides("Rear load", "tyre_load", "r", 0, 15, "kN"),
), "Left and right are estimates around the axle's values", "tyre_load_fl")
DAMAGE = Page("Damage", (
    Figure("Nose broken", "{damage_nose:.0f}%"), Figure("Floor broken", "{damage_floor:.0f}%"),
    Figure("Last failure", "{failure}"), Figure("Broken down", "{car_stopped}"), _four("Suspension left", "suspension", unit="%"),
), (
    Chart("Nose and floor broken", 0, 100, (("damage_nose", RED), ("damage_floor", AMBER)), "{damage_nose:.0f} / {damage_floor:.0f}%"),
    _sides("Front suspension", "suspension", "f", 0, 100, "%"), _sides("Rear suspension", "suspension", "r", 0, 100, "%"),
), needs="damage_nose")
BRAKES = Page("Brakes", (
    _both("Discs", "axle_brake_temp", unit=" C"), _both("Power", "brake_power", unit=" kW"),
    _both("Braking left", "axle_brake_bite", unit="%"),
    Figure("Bias set", "{brake_bias:.1f}% front"), Figure("Discs now", "{brake_share:.1f}% front"),
    Figure("Recovered", "{ers_harvest:.0f} kW"), Figure("Pedal", "{brake:.0f}%"), Figure("Braking", "{long_g:+.1f} g"),
    _four("Disc", "brake_temp", unit=" C"), Figure("Cooling ducts F / R", "{brake_duct_front:+.1f} / {brake_duct_rear:+.1f}"),
), (
    _axles("Discs", "axle_brake_temp", 0, 1200, "C"), _axles("Power", "brake_power", 0, 2500, "kW"),
    Chart("Pedal", 0, 100, (("brake", RED),), "{brake:.0f}%"),
    Chart("Front share of the disc braking", 40, 100, (("brake_share", BLUE),), "{brake_share:.0f}%"),
), "The motor brakes the rear too, so its discs do less. Ducts: -1 taped up, +1 open", "axle_brake_temp_front")
ENGINE = Page("Engine and battery", (
    Figure("Engine mode", "{engine_mode}"), Figure("Battery mode", "{ers_mode}"), Figure("Gear / rpm", "{gear:.0f} / {rpm:.0f}"),
    Figure("Battery", "{ers_charge:.0f}%"), Figure("Used this lap", "{ers_used_lap:.2f} MJ"),
    Figure("Braking gave back", "{ers_recovered_lap:.2f} MJ"),
    Figure("Motor", "{ers_deploy:+.0f} kW"), Figure("From braking", "{ers_harvest:.0f} kW"),
    Figure("From turbine", "{turbine_power:.0f} kW"), Figure("MGU-H direct", "{mguh_direct_power:.0f} kW"),
    Figure("Fuel", "{fuel_mass:.1f} kg"), Figure("Fuel flow", "{fuel_flow:.0f} kg/h"), Figure("Fuel flow allowed", "{fuel_limit:.0f} kg/h"), Figure("Car mass", "{car_mass:.0f} kg"),
    Figure("At the wheels", "{engine_power:.0f} kW"), Figure("Coolant", "{engine_temp:.0f} C"),
    Figure("Heat protection", "{engine_protection:.0f}% power"), Figure("Engine braking", "{engine_braking:.0f} kW"),
    Figure("Turbo boost", "{turbo_boost:.0f}%"), Figure("Against 11,100 rpm", "{engine_share:.0f}% power"),
    Figure("Radiator openings", "{cooling_opening:+.1f}"),
    Figure("Motor and recharging", "{motor_2026:+.0f} kW"), Figure("Overtake boost", "{override}"),
), (
    Chart("Battery", 0, 100, (("ers_charge", GREEN),), "{ers_charge:.0f}%"),
    Chart("Motor: + deploying, - recovering", -130, 130, (("ers_deploy", AMBER),), "{ers_deploy:+.0f} kW"),
    Chart("Power at the wheels", 0, 800, (("engine_power", WHITE),), "{engine_power:.0f} kW"),
    Chart("Engine speed", 4000, 15000, (("rpm", RED),), "{rpm:.0f} rpm"),
), "Radiator openings: -1 closed, +1 open", "ers_charge", "Engine", ("cooling_opening", ""))
AERO = Page("Car and aero", (
    Figure("Downforce", "{downforce:.1f} kN"), Figure("Drag", "{air_drag:.1f} kN"),
    Figure("Downforce / drag", "{lift_to_drag:.1f}"),
    Figure("Aero balance", "{aero_balance:.1f}% front"), Figure("DRS", "{drs}"), Figure("DRS flap", "{flap_position:.0f}% open"),
    Figure("Left by sliding", "{yaw_downforce:.0f}% downforce"), _both("Axle load", "axle_load", ".1f", " kN"),
    Figure("Wing change F / R", "{wing_front:+.1f} / {wing_rear:+.1f}"), Figure("Set-up grip", "{setup_grip:.1f}%"),
    _both("Ride height", "ride_height", ".1f", " mm"),
    Figure("Pitch", "{pitch:+.2f} deg"), Figure("Roll", "{roll:+.2f} deg"), Figure("Plank on road", "{plank_load:.1f} kN"),
    Figure("Weight at rest", "{weight_front:.1f}% front"), Figure("Against standard car", "{team_downforce:.1f}% downforce"),
), (
    Chart("Downforce", 0, 35, (("downforce", BLUE),), "{downforce:.1f} kN"),
    Chart("Drag", 0, 10, (("air_drag", RED),), "{air_drag:.1f} kN"),
    Chart("Aero balance", 20, 80, (("aero_balance", AMBER),), "{aero_balance:.1f}%"),
    _axles("Ride height", "ride_height", 0, 120, "mm"),
), needs="downforce", short="Aero")
WEATHER = Page("Track and weather", (
    Figure("Air", "{air_temp:.0f} C"), Figure("Road", "{road_temp:.0f} C"), Figure("Rain", "{rain:.1f} mm/h"),
    Figure("Wind", "{wind_speed:.0f} km/h"), Figure("Headwind", "{headwind:+.0f} km/h"),
    Figure("Crosswind", "{crosswind:+.0f} km/h"), Figure("Clouds", "{cloud:.0f}%"),
    Figure("Side push", "{side_force:+.2f} kN"), Figure("Air angle", "{air_angle:+.1f} deg"),
    Figure("Water here", "{track_water:.2f} mm"), Figure("Track grip here", "{surface_grip:.0f}%"),
), (
    Chart("Track grip under the car", 0, 110, (("surface_grip", GREEN),), "{surface_grip:.0f}%"),
    Chart("Water under the car", 0, 3, (("track_water", BLUE),), "{track_water:.2f} mm"),
    Chart("Headwind white, crosswind amber", -60, 60, (("headwind", WHITE), ("crosswind", AMBER)),
          "{headwind:+.0f} / {crosswind:+.0f} km/h"),
    Chart("Side push of the wind", -3, 3, (("side_force", BLUE),), "{side_force:+.2f} kN"),
), "Crosswind and side push: + is to the left", "rain", "Weather", ("side_force", "This car feels headwind, not crosswind"))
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
CONTROL = Page("Race control", (
    Figure("Race", "{race_control}"), Figure("Flag here", "{flag}"), Figure("Blue flag", "{blue_flag}"),
    Figure("Time penalty", "{penalty:.0f} s"), Figure("Times off the track", "{track_limits:.0f}"),
), (
    Chart("Speed", 0, 360, (("speed", WHITE),), "{speed:.0f} km/h"),
    Chart("Flag: 1 yellow, 2 double yellow", 0, 2, (("flag", AMBER),), "{flag}"),
), "A penalty is served at the next stop or added to the finishing time", "race_control", "Control")
ALL = (SIMPLE_OVERVIEW, OVERVIEW, TYRES, WHEELS, DAMAGE, BRAKES, ENGINE, AERO, WEATHER, RACE, CONTROL)


def pages(channels) -> tuple[Page, ...]:
    """The pages for these telemetry channels, each with only what is computed."""
    have = {ch.name for ch in channels if ch.modelled}
    return tuple(_trimmed(page, have) for page in ALL if page.needs in have)


def _trimmed(page: Page, have: set[str]) -> Page:
    return Page(page.title, tuple(f for f in page.figures if _fields(f.pattern) <= have),
                tuple(c for c in page.charts if {name for name, _ in c.lines} | _fields(c.caption) <= have),
                page.lacking[1] if page.lacking[0] and page.lacking[0] not in have else page.note, page.needs, page.short)


def _fields(pattern: str) -> set[str]:
    return {name for _, name, _, _ in Formatter().parse(pattern) if name}


def fill(pattern: str, now: dict) -> str:
    """`pattern` with the latest values: codes as words, and a dash for what is not known at the moment."""
    words = {name: "-" if math.isnan(now[name]) else names[int(now[name])] for name, names in WORDS.items() if name in now}
    return pattern.format(**{**now, **words}).replace("+nan", "-").replace("nan", "-")
