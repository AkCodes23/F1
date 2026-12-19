"""The comparison table: same fresh starts for every driver, and fair reading of the training logs."""
import json

import numpy as np

from f1sim.rl import compare
from f1sim.sim.expert import ExpertDriver


def expert(sim):
    return ExpertDriver(sim).act


def flat_out(sim):
    return lambda: np.tile([0.0, 1.0], (sim.n_cars, 1))


def test_expert_is_measured_clean_and_flat_out_is_not():
    good = compare.measure(expert, "Spielberg", "f1", starts=24, lappers=6)
    bad = compare.measure(flat_out, "Spielberg", "f1", starts=24, lappers=6)
    assert good["crash_rate"] == 0 and good["clean_laps"] == 1 and 1.0 < good["pace"] < 1.2
    assert good["spread_s"] < 1.0
    assert bad["crash_rate"] == 1 and bad["clean_laps"] == 0 and bad["pace"] is None


def test_equal_steps_uses_the_best_evaluation_within_the_smallest_total(tmp_path):
    def run(name, steps):
        folder = tmp_path / name
        folder.mkdir()
        rows = [{"minutes": float(i), "steps": s, "crash_rate": 0.1 * i,
                 "laps": [{"track": "Spielberg", "clean": True, "flying_s": 80.0 - 9 * i}]} for i, s in enumerate(steps)]
        (folder / "progress.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return folder

    picked = compare.at_equal_steps([run("slow", [0, 50, 100]), run("fast", [0, 90, 400])])
    assert picked["slow"]["steps"] == 100 and picked["fast"]["steps"] == 90
