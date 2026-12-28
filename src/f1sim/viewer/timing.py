"""What the timing tower lists, for a race and for every other kind of session. No graphics here."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from f1sim.race.penalties import FREE_STRIKES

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
    code: str = ""               # from here on as in TowerRow
    ahead: str = ""
    last: str = "-"
    best: str = "-"
    age: int = 0
    fastest: bool = False
    drs: bool = False
    penalty: str = ""
    flat: tuple[str, ...] = ()   # punctured tyres: fl, fr, rl, rr
    box: str = ""                # s at its box, while it is in the pit lane


BOARD = ("code", "ahead", "last", "best", "age", "fastest", "drs", "penalty", "flat", "box")
COLUMNS = {"interval": "INTERVAL", "leader": "LEADER", "last": "LAST LAP", "best": "BEST LAP", "stops": "LAPS / STOPS"}   # one at a time
NEXT_COLUMN = dict(zip(COLUMNS, [*list(COLUMNS)[1:], next(iter(COLUMNS))]))
WORDS = {PIT: "IN PIT", OUT: "OUT"}
NUMBERED = "Rules "        # drivers without a name of their own


def cell(row: Row, view: str) -> str:
    """What the column of a view says about a car."""
    if row.status in WORDS:
        return f"BOX {row.box}" if row.box and row.status == PIT else WORDS[row.status]
    return {"interval": row.ahead.capitalize(), "leader": row.gap.removesuffix(" s").capitalize(), "last": row.last, "best": row.best,
            "stops": f"{row.age} / {row.stops}"}[view]


def short_name(row: Row) -> str:
    """The team for a driver who only has a number, else the name."""
    return row.code if row.code and row.name.startswith(NUMBERED) else row.name.upper()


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
    control, race = getattr(session, "control", None), getattr(session, "race", None)
    recent = [] if control is None or race is None else [entry for entry in control.log[-6:] if race.t - entry.time < RECENT_MESSAGE_S]
    own = [entry for entry in recent if entry.car == getattr(session, "player", None)]
    if own:         # before anything else: it is your race, and a warning is the last chance to avoid a penalty
        return ("penalty", f"{own[-1].penalty} PENALTY FOR YOU: {own[-1].reason}") if own[-1].penalty else ("flag", f"WARNING: {own[-1].reason}")
    text = session.message() if hasattr(session, "message") else ""
    if text:
        return "flag", text
    if control is None or race is None:
        return "", ""
    if control.messages and race.t - control.messages[-1][0] < RECENT_MESSAGE_S:
        return "green" if control.messages[-1][1] == "GREEN" else "flag", control.messages[-1][1]
    given = [entry for entry in recent if entry.penalty]
    if given:
        return "penalty", f"{given[-1].penalty} PENALTY  {session.labels[given[-1].car]}: {given[-1].reason}"
    return "", ""


def stewards_note(session, c: int) -> tuple[str, str]:
    """(kind, text) of what the stewards hold against car `c` until it is served: "penalty", "warning" or "" for nothing."""
    control = getattr(session, "control", None)
    if control is None:
        return "", ""
    owed = [entry for entry in control.log if entry.car == c and entry.penalty] if control.time_penalty[c] > 0 else []
    if owed:
        return "penalty", f"{penalty_tag(session, c)} penalty: {owed[-1].reason}"
    left = int(control.warnings[c])
    return ("warning", f"Track limits: {left} of {FREE_STRIKES} warnings") if 0 < left <= FREE_STRIKES else ("", "")


def penalty_tag(session, c: int) -> str:
    """What car `c` still has to serve, as short as on television: +5s, or DT for a drive-through."""
    owed = session.control.penalties
    return " ".join(["DT"] * int(owed.drive_throughs[c]) + ([f"+{owed.seconds[c]:.0f}s"] if owed.seconds[c] > 0 else []))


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
