"""What the person chose and wants to find again: volume, size of the track map, and the steering wheel's calibration.

One small JSON file in the home folder, or where F1SIM_SETTINGS points. A file that cannot be read counts as empty, and
one that cannot be written is not an error: the choices then last until the window closes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def settings_file() -> Path:
    return Path(os.environ.get("F1SIM_SETTINGS") or Path.home() / ".f1sim" / "viewer.json")


def load_settings() -> dict:
    try:
        data = json.loads(settings_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(**changed) -> bool:
    """Change some entries and keep the rest. False if the file could not be written."""
    path = settings_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_text(json.dumps(load_settings() | changed, indent=1), encoding="utf-8")
        part.replace(path)
    except OSError:
        return False
    return True
