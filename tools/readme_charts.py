"""Charts of the README, drawn from the simulator: docs/images/*.svg.

    python tools/readme_charts.py            # lap-trace, circuits-atlas, architecture
"""
from __future__ import annotations

import argparse
import csv
import tempfile
import tomllib
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

IMAGES = Path(__file__).parents[1] / "docs" / "images"
VERSION = tomllib.loads((IMAGES.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
SURFACE, CARD, GRID, EDGE = "#12161d", "#1a202a", "#2a323f", "#3a4454"
TEXT, SOFT = "#efefef", "#a6adb8"
BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"      # validated together on these surfaces
LOW, HIGH = np.array([28, 62, 110]), np.array([176, 214, 255])   # one hue, dark to light
FONT = "system-ui, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
CIRCUIT_COLUMNS = 6
LAP_TRACK, LAP_CAR, LAPS, CHART_M = "Spielberg", "f1-2025-calibrated", 5, 1600


def text(x: float, y: float, words: str, size: int = 15, fill: str = TEXT, weight: int = 400, anchor: str = "start", mono: bool = False) -> str:
    font = ' font-family="ui-monospace, Consolas, Menlo, monospace"' if mono else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}"{font}>{escape(words)}</text>'


def box(x: float, y: float, w: float, h: float, fill: str = CARD, stroke: str = GRID) -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}"/>'


def path(xs, ys, stroke: str, wide: float = 2) -> str:
    points = "".join(f"{'L' if k else 'M'}{x:.1f} {y:.1f}" for k, (x, y) in enumerate(zip(xs, ys)))
    return f'<path d="{points}" fill="none" stroke="{stroke}" stroke-width="{wide}" stroke-linejoin="round" stroke-linecap="round"/>'


def page(name: str, w: int, h: int, about: str, parts: list[str]) -> None:
    (IMAGES / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="{FONT}" role="img" aria-label="{escape(about)}">\n'
        f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>\n' + "\n".join(parts) + "\n</svg>\n", encoding="utf-8")


def flying_lap() -> dict[str, np.ndarray]:
    """The fastest whole lap of one car alone in a short race, as --log writes it."""
    from f1sim.viewer.grand_prix import RaceSession
    with tempfile.TemporaryDirectory() as folder:
        session = RaceSession(LAP_TRACK, cars=1, laps=LAPS, car=LAP_CAR, log=Path(folder))
        while not session.race.finished and session.race.t < 100 * LAPS:
            session.step()
        session.telemetry.close()
        with open(Path(folder) / "car1.csv", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
    laps = [[row for row in rows if row["lap"] == str(k)] for k in range(2, LAPS + 1)]
    whole = [lap for lap in laps if lap and all(row["in_pit"] in ("", "0") for row in lap)]
    best = min(whole, key=lambda lap: float(lap[-1]["lap_time"]))
    return {key: np.array([float(row[key] or "nan") for row in best]) for key in best[0]}


def lap_trace() -> None:
    lap = flying_lap()
    at, end = lap["distance"] - lap["distance"][0], lap["distance"][-1] - lap["distance"][0]
    left, wide = 90, CHART_M - 90 - 40
    across = left + at / end * wide
    facts = (("Lap time", f"{lap['lap_time'][-1]:.2f} s"), ("Top speed", f"{lap['speed'].max():.0f} km/h"), ("Hardest braking", f"{-lap['long_g'].min():.1f} g"),
             ("Sideways, held 0.25 s", f"{_held(np.abs(lap['lat_g'])):.1f} g"), ("Most downforce", f"{lap['downforce'].max():.1f} kN"),
             ("From the battery", f"{lap['ers_used_lap'].max():.2f} MJ"))
    parts = [text(40, 52, f"A flying lap of {LAP_TRACK}", 30, weight=700),
             text(40, 80, f"{LAP_CAR}, version {VERSION}, one car alone in a race, 20 Hz log, nothing smoothed", 16, SOFT)]
    for k, (name, value) in enumerate(facts):
        x = 40 + k * 255
        parts += [box(x, 100, 243, 66), text(x + 16, 125, name, 14, SOFT), text(x + 16, 152, value, 21, weight=700)]
    panels = (("Speed, km/h", 190, (0, 100, 200, 300), 350, 0, (("", "speed", BLUE),)),
              ("Pedals, %", 110, (0, 50, 100), 105, -5, (("Throttle", "throttle", BLUE), ("Brake", "brake", ORANGE))),
              ("Downforce, kN", 110, (0, 10, 20, 30), 35, 0, (("", "downforce", BLUE),)),
              ("Ride height, mm", 110, (0, 30, 60), 75, 0, (("Front", "ride_height_front", BLUE), ("Rear", "ride_height_rear", ORANGE))),
              ("Electric power, kW", 120, (-120, 0, 120), 150, -150, (("Motor, below 0 it recovers", "ers_deploy", BLUE), ("Turbine straight to the motor", "mguh_direct_power", ORANGE))),
              ("Battery, %", 90, (0, 50, 100), 105, 0, (("", "ers_charge", BLUE),)))
    y = 206
    for title, high, ticks, top, low, series in panels:
        parts.append(text(left, y, title, 16, weight=600))
        x = CHART_M - 40
        for name, _, colour in reversed(series):
            if name:
                x -= 8.0 * len(name)
                parts += [text(x, y, name, 14, SOFT), f'<rect x="{x - 24}" y="{y - 7}" width="16" height="4" rx="2" fill="{colour}"/>']
                x -= 44
        y += 12
        down = lambda value: y + high * (top - value) / (top - low)
        for tick in ticks:
            parts += [f'<path d="M{left} {down(tick):.1f}H{left + wide}" stroke="{GRID}"/>', text(left - 10, down(tick) + 5, str(tick), 13, SOFT, anchor="end")]
        parts += [path(across, down(lap[key]), colour) for _, key, colour in series]
        y += high + 34
    parts += [text(left + m / end * wide, y - 6, f"{m:,} m", 13, SOFT, anchor="middle") for m in range(0, int(end) + 1, 500)]
    page("telemetry-lap-trace", CHART_M, round(y + 14), f"Speed, pedals, downforce, ride height, electric power and battery over a flying lap of {LAP_TRACK}", parts)
    print({name: value for name, value in facts})


def _held(values: np.ndarray, rows: int = 5) -> float:
    """The most that was kept up over so many rows of the log: a kerb gives single rows far above what the tyres hold."""
    return float(np.lib.stride_tricks.sliding_window_view(values, rows).min(axis=1).max())


def circuits_atlas() -> None:
    from f1sim.track.catalog_v2 import CIRCUITS, WAITING, load_track_v2
    names = [*CIRCUITS, *WAITING]
    w, h, gap = 243, 236, 12
    parts = [text(40, 52, f"{len(names)} circuits", 30, weight=700),
             text(40, 80, "Real length and shape, each drawn to fill its frame. Colour is height above the lowest point; the white bar is the start line.", 16, SOFT), text(1290, 52, "low", 14, SOFT, anchor="end"),
             '<defs><linearGradient id="h">' + "".join(f'<stop offset="{k}" stop-color="{shade(k)}"/>' for k in (0, 1)) + '</linearGradient></defs>',
             '<rect x="1300" y="41" width="200" height="12" rx="3" fill="url(#h)"/>', text(1510, 52, "high", 14, SOFT)]
    for k, name in enumerate(names):
        x, y = 40 + k % CIRCUIT_COLUMNS * (w + gap), 104 + k // CIRCUIT_COLUMNS * (h + gap)
        circuit = CIRCUITS.get(name) or WAITING[name]
        parts.append(box(x, y, w, h))
        track, height, _ = load_track_v2(name)
        climb = float(np.ptp(height))
        waits = "" if name in CIRCUITS else ", not raced yet"
        parts += [text(x + 14, y + 28, circuit.title.split(",")[0], 16, weight=600), text(x + 14, y + 48, f"{track.length / 1000:.3f} km, rises {climb:.0f} m{waits}", 13, SOFT)]
        parts += _outline(track, height, x + 20, y + 62, w - 40, h - 80)
    rows = -(-len(names) // CIRCUIT_COLUMNS)
    page("circuits-atlas", CHART_M, 104 + rows * (h + gap) + 36, "Outlines of all circuits, coloured by height", [
        *parts, text(40, 104 + rows * (h + gap) + 14, "Sources: TUMFTM racetrack database, f1-circuits, OpenStreetMap contributors (ODbL), USGS 3DEP. See THIRD_PARTY_LICENSES.md.", 13, SOFT)])


def shade(share: float) -> str:
    return "#" + "".join(f"{round(c):02x}" for c in LOW + share * (HIGH - LOW))


def _outline(track, height: np.ndarray, x: float, y: float, w: float, h: float, step: int = 6) -> list[str]:
    centre = track.centre * (1, -1)
    low, size = centre.min(axis=0), np.ptp(centre, axis=0)
    scale = min(w / size[0], h / size[1])
    xy = (centre - low - size / 2) * scale + (x + w / 2, y + h / 2)
    share = np.round((height - height.min()) / max(np.ptp(height), 1e-6) * 11) / 11
    n, out, first = len(xy), [], 0
    for i in range(step, n + step, step):                 # one line for each stretch of the same colour
        j = min(i, n)
        if j == n or share[j] != share[first]:
            along = [*range(first, j, step), j % n]
            out.append(path(xy[along, 0], xy[along, 1], shade(float(share[first])), 5))
            first = j % n
    across = track.tangent[0] * (1, -1)
    a, b = xy[0] + 9 * np.array([-across[1], across[0]]), xy[0] - 9 * np.array([-across[1], across[0]])
    return [*out, path((a[0], b[0]), (a[1], b[1]), "#ffffff", 3)]


def architecture() -> None:
    parts = [text(40, 52, "How the simulator is built", 30, weight=700),
             text(40, 80, "Physics, racing and training run without a window. The viewer only reads what they compute.", 16, SOFT)]
    core = (("track/", ("24 circuits, 1:1 scale", "Edges, heights, DRS zones", "Kerbs, gravel, barriers", "Racing lines")),
            ("car/", ("f1 and f1-2025, frozen", "f1-2025-calibrated", "f1-2026", "Wings for each circuit")),
            ("sim/", ("Compiled physics steps", "Tyres, brakes, power unit", "Weather, damage, bumps", "Driver at the limit")),
            ("race/", ("16 cars, wakes, contact", "Pit stops and strategy", "Flags, safety car, penalties", "Weekends and seasons")))
    parts += [box(40, 104, 1000, 356, SURFACE, BLUE), text(62, 136, "Headless core", 18, weight=700), text(200, 136, "src/f1sim, NumPy, SciPy, Numba", 14, SOFT)]
    for k, (name, lines) in enumerate(core):
        x = 62 + k * 242
        parts += _card(x, 156, 230, 148, name, lines)
        if k:
            parts.append(_arrow(x - 12, 230, x, 230))
    parts += _card(62, 324, 472, 116, "data/", ("Circuits, run-off, kerbs and pit lanes with their sources", "Published figures and fits of real laps"))
    parts += _card(546, 324, 472, 116, "realism/ and tools/", ("python -m f1sim.realism compares every figure with real data", "Fits, studies and checks"))
    parts += [box(1070, 104, 490, 356, SURFACE, ORANGE), text(1092, 136, "Training", 18, weight=700), text(1184, 136, "src/f1sim/rl, PyTorch", 14, SOFT)]
    parts += _card(1092, 156, 446, 88, "env.py, racing.py", ("Gymnasium environments, alone and in traffic",))
    parts += _card(1092, 256, 446, 88, "train.py, tune.py, evaluate.py", ("FastTD3, FlashSAC, PPO, SAC, TQC, Apprentice",))
    parts += _card(1092, 356, 446, 84, "tools/cloud_train.py", ("The same runs on Modal",))
    parts += [_arrow(1040, 200, 1092, 200), _arrow(540, 460, 540, 544), _arrow(1315, 460, 1315, 544), text(554, 496, "state and telemetry", 14, SOFT), text(1329, 496, "trained models", 14, SOFT),
              f'<path d="M40 512H1560" stroke="{EDGE}" stroke-dasharray="8 7"/>', text(40, 502, "The core never imports the viewer", 14, SOFT)]
    parts += [box(40, 544, 1520, 226, SURFACE, AQUA), text(62, 576, "Race window", 18, weight=700), text(190, 576, "src/f1sim/viewer, Ursina and Panda3D", 14, SOFT)]
    window = (("grand_prix.py, race.py", ("16-car races, take over any car", "Season mode, weather, battery", "Replays")),
              ("stage.py, tv_cameras.py", ("Cars, safety car, crews", "Chase, onboard, TV, helicopter", "Night races, rain, smoke")),
              ("pages.py, hud.py", ("Timing tower and track map", "10 telemetry pages", "Steering wheel")),
              ("sound.py, quality.py", ("Engine, tyres, wind", "Low, medium, high picture", "for weak and strong laptops")))
    for k, (name, lines) in enumerate(window):
        parts += _card(62 + k * 372, 596, 360, 152, name, lines)
    page("architecture", CHART_M, 800, "The headless core feeds training and the separate race window; nothing flows back from the window", parts)


def _card(x: float, y: float, w: float, h: float, name: str, lines: tuple[str, ...]) -> list[str]:
    return [box(x, y, w, h), text(x + 16, y + 30, name, 16, weight=600, mono=True), *(text(x + 16, y + 56 + 22 * k, line, 15, SOFT) for k, line in enumerate(lines))]


def _arrow(x0: float, y0: float, x1: float, y1: float) -> str:
    head = f"M{x1 - 7} {y1 - 5}L{x1} {y1}L{x1 - 7} {y1 + 5}" if y0 == y1 else f"M{x1 - 5} {y1 - 7}L{x1} {y1}L{x1 + 5} {y1 - 7}"
    return f'<path d="M{x0} {y0}L{x1} {y1}{head}" stroke="{SOFT}" stroke-width="2" fill="none"/>'


CHARTS = {"lap-trace": lap_trace, "circuits-atlas": circuits_atlas, "architecture": architecture}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chart", nargs="*", choices=[[], *CHARTS])
    for chosen in parser.parse_args().chart or CHARTS:
        CHARTS[chosen]()
