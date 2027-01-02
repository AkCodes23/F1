"""Runs in a shared folder, so that any computer can go on with one whose own was switched off.

    <shared>/<run>.a.tar, <run>.b.tar   the whole folder of the run, written in turn: one is always complete
    <shared>/<run>.memory.a.pt, .b.pt   its replay memory (memory.py), which is large and kept less often
    <shared>/<run>.json                 which of them is the newest, its checksum, how far it is, who works on it and when that was written

A run belongs to whoever wrote last, for HELD_S seconds; then another computer may take it. That only works if runs are kept more often than that.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import time
import uuid
from pathlib import Path

HELD_S = 900.0
MEMORY = "memory.pt"
HALF_WRITTEN = ("_new", ".partial")


class Taken(RuntimeError):
    """Another computer is at work on this run."""


def myself(runs: Path) -> str:
    """Who this is: the same after a restart in the same folder."""
    path = Path(runs) / "computer.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(uuid.uuid4().hex[:12])
    return path.read_text()


def note_of(name: str, shared: Path) -> dict:
    """What the shared folder knows about a run; {} if nothing."""
    path = Path(shared) / f"{name}.json"
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write(path: Path, content: bytes) -> None:
    fresh = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.partial")
    with open(fresh, "wb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    os.replace(fresh, path)


def _packed(folder: Path) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.name != MEMORY and not any(part in path.name for part in HALF_WRITTEN):
                tar.add(path, path.name)
    return out.getvalue()


def _put(content: bytes, before: dict, shared: Path, name: str) -> dict:
    """Write over the older one of two files. What to remember about it."""
    which = "b" if before.get("which") == "a" else "a"
    _write(Path(shared) / name.format(which), content)
    return {"which": which, "checksum": hashlib.sha256(content).hexdigest(), "older": {k: before[k] for k in ("which", "checksum") if k in before}}


def _get(note: dict, shared: Path, name: str) -> tuple[bytes, dict] | None:
    """The newest of the two files that is complete."""
    for kept in (note, note.get("older") or {}):
        path = Path(shared) / name.format(kept.get("which"))
        content = path.read_bytes() if path.exists() else b""
        if content and hashlib.sha256(content).hexdigest() == kept.get("checksum"):
            return content, {k: kept[k] for k in ("which", "checksum")}
    return None


def give(folder: Path, shared: Path, who: str, finished: bool = False, **more) -> None:
    """Keep the run as it stands. Raises Taken if somebody else has gone on with it in the meantime: then this one is out of date."""
    folder, shared = Path(folder), Path(shared)
    shared.mkdir(parents=True, exist_ok=True)
    before = note_of(folder.name, shared)
    if before and before["who"] != who:
        raise Taken(f"{folder.name} is now in the hands of {before['who']}")
    note = _put(_packed(folder), before, shared, folder.name + ".{}.tar")
    memory, kept = folder / MEMORY, before.get("memory", {})
    if finished:
        kept = {}
    elif memory.exists() and memory.stat().st_mtime_ns != kept.get("written"):
        kept = _put(memory.read_bytes(), kept, shared, folder.name + ".memory.{}.pt") | {"written": memory.stat().st_mtime_ns}
    note |= {"memory": kept, "who": who, "at": time.time(), "finished": finished, **more}
    _write(shared / f"{folder.name}.json", json.dumps(note, indent=2).encode())
    if finished:        # hundreds of megabytes that nobody reads again: on 2 January 2027 they had filled the shared folder
        for old in shared.glob(folder.name + ".memory.*.pt"):
            old.unlink(missing_ok=True)


def let_go(name: str, shared: Path, who: str) -> None:
    """Anybody may take the run at once."""
    note = note_of(name, shared)
    if note and note["who"] == who:
        _write(Path(shared) / f"{name}.json", json.dumps(note | {"at": 0.0}, indent=2).encode())


def take(name: str, runs: Path, shared: Path, who: str | None) -> bool:
    """Bring the run here as it was last kept, and hold it for `who`; None only looks. False if the shared folder does not have it.

    What lies here under that name is replaced: the shared folder is always the newer one or the same."""
    note = note_of(name, shared)
    if not note:
        return False
    if who and note["who"] != who and not note["finished"] and time.time() - note["at"] < HELD_S:
        raise Taken(f"{name}: {note['who']} kept it {time.time() - note['at']:.0f} s ago; it is free after {HELD_S:.0f} s")
    if (found := _get(note, shared, name + ".{}.tar")) is None:
        raise RuntimeError(f"neither copy of {name} in {shared} is complete")
    content, kept = found
    folder = Path(runs) / name
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        if old.is_file():
            old.unlink()
    with tarfile.open(fileobj=io.BytesIO(content)) as tar:
        tar.extractall(folder, filter="data")
    if who and not note["finished"]:
        note |= kept | {"who": who, "at": time.time()}
        if memory := _get(note.get("memory", {}), shared, name + ".memory.{}.pt"):
            (folder / MEMORY).write_bytes(memory[0])
            note["memory"] |= memory[1] | {"written": (folder / MEMORY).stat().st_mtime_ns}
        _write(Path(shared) / f"{name}.json", json.dumps(note, indent=2).encode())
    return True
