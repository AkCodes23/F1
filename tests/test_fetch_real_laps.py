"""Fetching another circuit's lap must leave the laps that are there already alone. Nothing is downloaded here."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "fetch_real_laps.py"
START = "2025-05-01T12:00:00+00:00"


@pytest.fixture
def tool(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("fetch_real_laps", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OUT", tmp_path)
    (tmp_path / "Monza.csv").write_text("kept")
    (tmp_path / "laps.json").write_text(json.dumps({"Monza": {"lap_s": 78.792, "year": 2025}}, indent=2))
    return module


def answers(query: str) -> list[dict]:
    if query.startswith("sessions"):
        return [{"circuit_short_name": "Imola", "session_key": 1, "year": 2025}] if "2025" in query else []
    if query.startswith("laps"):
        return [{"lap_duration": 40.0, "date_start": START, "driver_number": 4, "session_key": 1, "st_speed": 300,
                 **{f"duration_sector_{k}": 10.0 for k in (1, 2, 3)}}]
    dates = [f"2025-05-01T12:00:{k / 4:09.6f}+00:00" for k in range(160)]
    if query.startswith("car_data"):
        return [{"date": d, "speed": 200, "rpm": 11000, "n_gear": 6, "throttle": 100, "brake": 0, "drs": 8} for d in dates]
    return [{"date": d, "x": 10 * k, "y": 0, "z": 0} for k, d in enumerate(dates)]


def test_a_new_circuit_is_added_and_the_old_ones_are_kept(tool, tmp_path, monkeypatch):
    before = (tmp_path / "laps.json").read_bytes()
    monkeypatch.setattr(tool, "get", answers)
    monkeypatch.setattr(sys, "argv", ["fetch", "--only", "Monza", "Imola"])
    tool.main()
    after = (tmp_path / "laps.json").read_bytes()
    assert after.startswith(before.rstrip().removesuffix(b"}").rstrip())
    assert json.loads(after)["Imola"]["lap_s"] == 40.0 and (tmp_path / "Imola.csv").exists()
    assert (tmp_path / "Monza.csv").read_text() == "kept"


def test_nothing_is_asked_for_when_every_lap_is_there(tool, monkeypatch):
    monkeypatch.setattr(tool, "get", lambda query: pytest.fail(f"asked for {query}"))
    monkeypatch.setattr(sys, "argv", ["fetch", "--only", "Monza"])
    tool.main()


def test_the_free_limit_of_thirty_requests_a_minute_is_kept(tool):
    assert tool.PAUSE_S >= 2
