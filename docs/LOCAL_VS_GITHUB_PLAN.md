# Local vs GitHub Reconciliation Plan (2026-12-21)

This document inventories the exact measured diff between local `F1-RL-Sim` (`1db6b7d`) and GitHub `origin/main` (`5d0e249`), and defines the safe path to converge them into one history without deleting local-only data.

## 1. Exact Inventory (Measured)

### Only on GitHub `origin/main` (`57` files)
- **Godot viewer and exporters (`42` files)**: `godot/` (`38` files), `src/f1sim/viewer/godot_export.py`, `src/f1sim/viewer/godot_stream.py`, `tests/test_godot_export.py`, `tests/test_godot_stream.py`. Removed intentionally in local `F1-RL-Sim` per the owner's decision.
- **Team logos (`8` files)**: `data/local/logos/*.webp` (`ALP`, `AMR`, `AUD`, `FER`, `MCL`, `MER`, `RBR`, `WIL`). Present on local disk, intentionally ignored by local `.gitignore` (not deleted).
- **Diagnostic tools (`2` files)**: `tools/race_event_log.py`, `tools/race_trace.py`. Synced into local `F1-RL-Sim\tools\` today.
- **Repo metadata and docs images (`5` files)**: `.github/workflows/tests.yml`, `LICENSE`, `docs/images/circuits.jpg`, `docs/images/training-live.jpg`, `docs/images/yas-marina.jpg`.

### Only in Local `F1-RL-Sim` (`30` files)
- **Local pit lanes (`26` files)**: `data/pit_lanes/*` (24 circuit CSVs, `lanes.json`, `SOURCE.md`). Tracked in local orphan commit `4f902c9`, but **must stay out of GitHub** per `RULES.md`.
- **Headless roster split (`2` files)**: `src/f1sim/race/field.py`, `src/f1sim/race/roster.py` (with `viewer/field.py` and `viewer/liveries.py` re-exporting them so `race/` never imports `viewer/`).
- **Local docs and tests (`2` files)**: `docs/MASTER_PLAN_2026-12-21.md`, `tests/test_evaluate.py` (the latter is also in open PR #10).

### Modified Between Local and `origin/main` (`77` files)
- **PR #8 (`5` files)**: `src/f1sim/race/full_race.py`, `race.py`, `telemetry.py`, `wake.py`, `tests/test_car_realism_fixes.py`. Already synced locally (`FRONT_SHIFT = 0.29`, `0.31 kg/km` fuel, `mguh_direct_power`).
- **PR #10 (`21` files)**: `sim/wheels.py`, `sim/cooling.py`, `sim/full.py`, `race/pitstops.py`, `race/control.py`, `race/red_flag.py`, `race/sessions.py`, `rl/evaluate.py`, `rl/train.py`, `rl/compare.py`, `rl/env.py`, `rl/racing.py`, `rl/tune.py`, `docs/FEATURES.md`, and matching tests. Already synced locally.
- **Takeover fixes (`14` files in `1db6b7d`)**: Bug Hunt #3, #4, #7, #8, #9, #10, `cars=16` fix in `tests/test_pitstops.py`, and 3D viewer upgrades (`grand_prix.py`, `pages.py`).
- **16-car + `PIT_SIDE_M` + `RULES.md` edits**: `RULES.md`, `src/f1sim/race/grid.py`, `src/f1sim/race/drivers.py`, `src/f1sim/race/sessions.py`, `tests/test_race.py`, `tests/test_race_places.py`, `tests/test_sessions.py`.
- **Earlier local lint/type cleanups**: `src/f1sim/race/components.py`, `season.py`, `rl/store.py` (`read_progress`), `pyproject.toml`, `.gitignore`, `README.md`, `docs/CALIBRATION.md`, `data/*/SOURCE.md`, Godot-free `viewer/race.py`, `replay.py`, `launch.py`, `session.py`, `field.py`, `liveries.py`, and test cleanups (`isinstance(..., int)` / unused imports / markers).

## 2. Critical Safety Constraint

Never run `git checkout origin/main`, `git reset --hard`, or merge `origin/main` blindly inside `F1-RL-Sim`. Because local orphan commit `4f902c9` tracks `data/pit_lanes/*`, switching directly to a tree without those files would delete them from disk.

## 3. Recommended Reconciliation Path

### Option A (Recommended — Keep GitHub Godot intact until explicit delete approval)
1. Merge open PR #10 (`feat/realism-upgrades`) into GitHub `main`.
2. When ready to land the dirty-air balance shift, merge draft PR #8 (`project-thread-kqvmuy`) into GitHub `main` (0 file overlap with PR #10).
3. From the isolated GitHub clone `F1-realism-pr`, branch `feat/takeover-sync` off the updated `origin/main` and port only the verified local improvements:
   - Takeover bug fixes (`giving_way.py`, `pitstops.py`, `red_flag.py`, `weather.py`, `evaluate.py`, `grand_prix.py`, `pages.py`, and tests).
   - 16-car defaults (`grid.py`, `sessions.py`, `tests/test_race.py`, `test_race_places.py`, `test_sessions.py`, `test_pitstops.py`) and `PIT_SIDE_M` (`race/drivers.py`).
   - Headless split (`race/field.py`, `race/roster.py`, plus `viewer/field.py` and `viewer/liveries.py` re-exports).
   - Bug Hunt #6 fix (`tools/make_tyre_plans.py`, `src/f1sim/race/tyre_plans.py`) and any fixes from the 93-file test sweep.
   - `tools/race_event_log.py` and `tools/race_trace.py` stay as-is from `origin/main`.
   - `data/pit_lanes/` remains gitignored and untracked on GitHub, intact on laptop disk.
4. Open PR #11 and merge once local verification passes.
5. Do not delete `F1-RL-Sim`, `F1-realism-pr`, or any `runs/` / `out/` folder without the owner's explicit yes.

### Option B (Also remove Godot on GitHub)
Same as Option A, plus delete the `42` Godot files from `AkCodes23/F1` and drop the 2 Godot scripts from `pyproject.toml`. Requires the owner's explicit approval per `RULES.md` ("Never delete anything without asking the owner first").
