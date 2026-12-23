"""What changed between two reports: every figure whose miss grew or shrank."""
from __future__ import annotations

from .figures import MISSING

LEAST = 0.01      # changes below this are not named: % or the figure's own unit. The report itself has no noise
CLEAR = 0.05      # share of the limit (or of the old miss where there is none) from which a change counts [E]


def compare(before: dict, now: dict) -> dict:
    old, new = ({f["id"]: f for f in report["figures"]} for report in (before, now))
    both = [i for i in new if i in old]
    changed, other = [], []
    for i in both:
        a, b = old[i], new[i]
        if a.get("over") != b.get("over"):  # means over other circuits say nothing about each other
            other.append(i)
            continue
        if None in (a["size"], b["size"]) or abs(b["size"] - a["size"]) < LEAST:
            continue
        scale = b["limit"] or a["size"] or 1.0
        kind = "small" if abs(b["size"] - a["size"]) < CLEAR * scale else "better" if b["size"] < a["size"] else "WORSE"
        changed.append({"id": i, "before": a["size"], "now": b["size"], "unit": b["error_unit"], "kind": kind,
                        "verdict": [a["verdict"], b["verdict"]], "by": round((b["size"] - a["size"]) / scale, 4)})
    lost = [i for i in both if new[i]["verdict"] == MISSING != old[i]["verdict"] and i not in other]
    asked, sections = {c["circuit"] for c in now["circuits"]}, {f["section"] for f in new.values()}
    gone = [i for i in set(old) - set(new) if old[i]["where"] in asked and old[i]["section"] in sections]  # the rest was not asked for
    return {"compared": len(both) - len(other), "over_other_circuits": other, "changed": sorted(changed, key=lambda c: (-abs(c["by"]), c["id"])), "no_longer_measured": lost,
            "only_before": sorted(gone), "only_now": sorted(set(new) - set(old))}


def as_text(told: dict, shown: int = 40) -> str:
    changed, count = told["changed"], lambda kind: sum(c["kind"] == kind for c in told["changed"])
    lines = [f"{told['compared']} figures compared: {count('better')} better, {count('WORSE')} worse, {count('small')} moved a little, "
             f"{told['compared'] - len(changed)} the same."
             + f" Not compared: {len(told['over_other_circuits'])} means, because they are over other circuits than before." * bool(told["over_other_circuits"]), ""]
    if changed:
        lines += ["| Figure | Miss before | now | | Verdict |", "|---|---|---|---|---|"]
        for c in sorted(changed, key=lambda c: c["kind"] == "small")[:shown]:
            a, b = c["verdict"]
            lines.append(f"| {c['id']} | {c['before']:.2f} {c['unit']} | {c['now']:.2f} {c['unit']} | {c['kind']} | {a if a == b else f'{a} -> {b}'} |")
        if len(changed) > shown:
            lines.append(f"\n{len(changed) - shown} more are in the JSON file.")
    for title, names in (("No longer measured", told["no_longer_measured"]), ("Only in the old report", told["only_before"])):
        if names:
            lines += ["", f"{title}: {', '.join(names[:shown])}{' ...' if len(names) > shown else ''}"]
    return "\n".join(lines)
