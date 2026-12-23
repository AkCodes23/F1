"""The report as readable text. Everything in it is also in the JSON file."""
from __future__ import annotations

from .figures import FAIL, INFO, MISSING, PASS

TITLES = {"lap": "Lap time", "corners": "Corners", "straights": "Straights", "braking": "Braking", "traction": "Driving out of corners",
          "power": "Power at the wheels, engine and motor together", "pit lane": "Pit lane", "tyres": "Tyres",
          "race": "Overtakes and safety cars"}
GROUP_NOTE = ("fit: tyres, power, brakes and traction were fitted on these circuits. check: never used to choose a value. "
              "other: measured widths. estimated widths: judge no corner there. The wings (drag) and the DRS zones come from the same real lap on every "
              "circuit, so straights are independent nowhere.")
HOW = ("Miss: mean of ours against real, + means larger. Size: mean size of the single misses, which the verdict goes by. "
       "Resolution: how far one single event may be off through the data alone. `?`: within that resolution the verdict could be the other one.")


def markdown(report: dict) -> str:
    figures, circuits = report["figures"], {c["circuit"]: c for c in report["circuits"]}
    singles = [f for f in figures if f["where"] in circuits]
    count = {v: sum(f["verdict"] == v for f in singles) for v in (PASS, FAIL, INFO, MISSING)}
    out = [f"# How real is {report['car']}?", "",
           f"Made {report['made']} by `python -m f1sim.realism`{' --quick' if report['quick'] else ''}, code {report['code']}. "
           f"{len(circuits)} circuits. Of their single figures {count[PASS]} are within their limit, {count[FAIL]} outside, {count[INFO]} without a limit, "
           f"{count[MISSING]} without data.", "", HOW, ""]
    if "against" in report:
        from .against import as_text
        out += ["## Against the earlier report", "", as_text(report["against"]), ""]
    out += _laps(figures, circuits)
    places = set(circuits)
    for section in dict.fromkeys(f["section"] for f in figures):
        here = [f for f in figures if f["section"] == section]
        overall = [f for f in here if f["where"] not in places]
        out += [f"## {TITLES.get(section, section)}", ""] + _table(overall or here)
    out += _details([f for f in figures if f["where"] in places], places) + ["## Sources", ""]
    out += [f"- {s}" for s in dict.fromkeys(f["source"] for f in figures if f["source"])]
    return "\n".join(out) + "\n"


def _laps(figures: list[dict], circuits: dict) -> list[str]:
    out = ["## Ideal lap of every circuit", "", GROUP_NOTE, "", "| Circuit | Group | Widths | Real, s | Ideal, s | Miss | Limit | |",
           "|---|---|---|---|---|---|---|---|"]
    for f in figures:
        if f["what"] == "ideal lap" and f["where"] in circuits:
            c = circuits[f["where"]]
            widths = "estimated" if c["estimated_widths"] else "measured"
            out.append(f"| {f['where']} | {c['group']} | {widths} | " + (
                f"{f['real']:.2f} | {f['ours']:.2f} | {f['error']:+.1f}% | {f['limit']:g}% | {verdict(f)} |" if f["real"] is not None
                else f"- | - | - | - | {f['verdict']}: {f['note']} |"))
    return out + [""]


def _table(figures: list[dict]) -> list[str]:
    out = ["| | Where | Real | Ours | Miss | Size | Limit | Resolution | Events | |", "|---|---|---|---|---|---|---|---|---|---|"]
    return out + [_row(f) for f in figures] + [""]


def _row(f: dict) -> str:
    if f["ours"] is None:  # the real figure may be known all the same
        real = "-" if f["real"] is None else f"{f['real']:.2f} {f['unit']}"
        return f"| {f['what']} | {f['where']} | {real} | - | - | - | - | - | 0 | {f['verdict']}: {f['note']} |"
    unit, digits = f["error_unit"], 1 if f["error_unit"] in ("%", "km/h", "m", "kW") else 3 if f["error_unit"] == "s/lap" else 2
    space = "" if unit == "%" else " "
    show = lambda x, sign="": "-" if x is None else f"{x:{sign}.{digits}f}{space}{unit}"
    return (f"| {f['what']} | {f['where']} | {f['real']:.{_digits(f)}f} {f['unit']} | {f['ours']:.{_digits(f)}f} | {show(f['error'], '+')} | "
            f"{show(f['size'])} | {show(f['limit'])} | {show(f['resolution'])} | {f['events']} | {verdict(f)} |")


def _digits(f: dict) -> int:
    return 0 if f["unit"] in ("kW", "laps") else 1 if f["unit"] in ("km/h", "m") else 3 if f["unit"] == "s/lap" else 2


def verdict(f: dict) -> str:
    return f["verdict"] + (" ?" if f["unsure"] else "")


def _details(figures: list[dict], places: set) -> list[str]:
    """Outside their limit, farthest first: the list to work through."""
    failed = sorted((f for f in figures if f["verdict"] == FAIL), key=lambda f: (-f["size"] / (f["limit"] or 1.0), f["id"]))
    if not failed:
        return []
    return [f"## Outside the limit, by circuit ({len(failed)})", "", "The farthest first, 60 at most; the JSON file has all, and every single corner.",
            ""] + _table(failed[:60])
