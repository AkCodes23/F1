"""What the timing tower lists, for a race and for every other kind of session. No graphics here."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

RACING, PIT, OUT, FINISHED = "racing", "pit", "out", "finished"
STANDING_MPS, STANDING_AFTER_S = 0.5, 2.0
RECENT_MESSAGE_S = 8.0     # how long a message stays up once the road is clear
STILL = {"speed", "throttle", "brake", "rpm", "tow", "drs", "drs_allowed"}
SLIPSTREAM_FROM = 3.0      # % of drag saved below which it is not worth a mark


class Row(NamedTuple):
    """As TowerRow in grand_prix.py, with a second line for sessions that are not races."""
    car: int
    place: int | None
    number: int
    name: str
    gap: str
    tyre: str = ""
    stops: int = 0
    status: str = RACING
    helped: bool = False
    detail: str = ""
    detail_right: str = ""
    ahead: str = ""              # from here on as in TowerRow
    closing: float = np.nan
    last: str = "-"
    best: str = "-"
    age: int = 0
    gained: int = 0
    fastest: bool = False
    personal_best: bool = False
    drs: bool = False


BOARD = ("ahead", "closing", "last", "best", "age", "gained", "fastest", "personal_best", "drs")
COLUMNS = {"gaps": ("AHEAD", "LEADER", "LAST LAP"), "laps": ("AHEAD", "LAST LAP", "BEST LAP"), "short": ("AHEAD",), "grid": ()}
NEXT_COLUMNS = {"grid": "gaps", "gaps": "laps", "laps": "short", "short": "gaps"}
_FIELD = {"AHEAD": "ahead", "LEADER": "gap", "LAST LAP": "last", "BEST LAP": "best"}
WORDS = {PIT: "PIT", OUT: "OUT"}


def cells(row: Row, view: str) -> tuple[str, ...]:
    """What the columns of a view say about a car. The first one tells when it is in the pits or out."""
    texts = ["" if name == "LEADER" and row.gap == "leader" else getattr(row, _FIELD[name]) for name in COLUMNS[view]]
    if row.status in WORDS and texts:
        texts = [WORDS[row.status], *("" if row.status == OUT or _FIELD[name] == "gap" else text
                                      for name, text in zip(COLUMNS[view][1:], texts[1:]))]
    return tuple(texts)


def clock(seconds) -> str:
    if seconds is None or not np.isfinite(seconds):
        return "-"
    return f"{int(seconds // 60)}:{seconds % 60:06.3f}"


def where_text(now: dict) -> str:
    """Where a car is and the time of its lap, from its latest telemetry. The pit lane lies beyond the track limits."""
    lap = f"lap {now['lap']:.0f}" if now["lap"] else "out lap"
    if now.get("in_pit", 0) == 1:
        return f"Pit lane, {lap}   {clock(now['lap_time'])}"
    against = (("best", now["delta"]), ("last", now["delta_last"]))
    known = [f"{seconds:+.2f} to {which}" for which, seconds in against if not np.isnan(seconds)]
    delta = "   " + ", ".join(known) if known else ""
    return f"{lap.capitalize()}, sector {now['sector']:.0f}   {clock(now['lap_time'])}{delta}"


def at_rest(now: dict) -> dict:
    """The last values of a car that is out or has parked: what moves with the car is zero by now."""
    return {name: 0.0 if name in STILL else value for name, value in now.items()}


def rows_of(session) -> list[Row]:
    """In the order to show them: a race by place, training sessions by how far each car has come."""
    if hasattr(session, "tower"):
        helped = getattr(session, "helped", None)
        return [Row(r.car, r.place, r.number, r.name, r.gap, r.tyre, r.stops, r.status,
                    bool(helped is not None and helped[r.car]), **{k: getattr(r, k) for k in BOARD if hasattr(r, k)})
                for r in session.tower()]
    sim = session.sim
    order = sorted(range(sim.n_cars), key=lambda c: -(sim.start[c] + sim.travelled[c]))
    return [_plain_row(session, c) for c in order]


def _plain_row(session, c: int) -> Row:
    sim = session.sim
    name, _, detail = session.labels[c].partition(", ")
    standing = sim.v[c] < STANDING_MPS and sim.t[c] > STANDING_AFTER_S
    share = sim.s[c] / sim.tracks[sim.track_id[c]].length
    gap = "off track" if sim.off[c] else "standing" if standing else f"lap {sim.laps[c] + 1}  {share:.0%}"
    best = session.telemetry.best_lap(c)
    return Row(c, None, c + 1, name, gap, status=OUT if sim.off[c] else RACING, detail=detail or "best lap",
               detail_right=clock(best))


def lap_text(session, followed: int) -> tuple[str, str]:
    """(caption, figure) of the lap counter: the leader's lap in a race, the followed car's elsewhere."""
    sim, laps = session.sim, getattr(session, "laps", None)
    if not laps:
        return "LAP", str(int(sim.laps[followed]) + 1)
    return "LAP", f"{min(int(sim.laps.max()) + 1, laps)}/{laps}"


def announcement(session) -> tuple[str, str]:
    """(kind, text) of what race control has to say: kind is "flag", "penalty" or "" when there is nothing."""
    text = session.message() if hasattr(session, "message") else ""
    if text:
        return "flag", text
    control, race = getattr(session, "control", None), getattr(session, "race", None)
    if control is None or race is None:
        return "", ""
    if control.messages and race.t - control.messages[-1][0] < RECENT_MESSAGE_S:
        return "green" if control.messages[-1][1] == "GREEN" else "flag", control.messages[-1][1]
    given = [entry for entry in control.log[-1:] if entry.penalty and race.t - entry.time < RECENT_MESSAGE_S]
    if given:
        return "penalty", f"{given[0].penalty} PENALTY  {session.labels[given[0].car]}: {given[0].reason}"
    return "", ""


def slipstream_mark(now: dict) -> str:
    """For the driver's panel, from telemetry. Empty while the car drives in clean air."""
    tow = now.get("tow", 0.0)
    return f"-{tow:.0f}% drag" if tow > SLIPSTREAM_FROM else ""


def step_towards(values: np.ndarray, targets: np.ndarray, dt: float, rate: float = 9.0) -> np.ndarray:
    """Positions after `dt`, gliding to their targets and stopping there."""
    moved = values + (targets - values) * (1 - np.exp(-rate * dt))
    return np.where(np.abs(targets - moved) < 0.3, targets, moved)


def next_car(rows: list[Row], car: int) -> int:
    """The car listed below `car`, and the first one after the last."""
    cars = [row.car for row in rows]
    return cars[(cars.index(car) + 1) % len(cars)] if car in cars else cars[0]
