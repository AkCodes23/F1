# Master Plan — 2026-12-21 (Takeover)

Owner: the maintainer. Active workspace: `F1-RL-Sim`. This plan captures everything completed on 2026-12-21 and the prioritized queue of remaining fixes, realism upgrades, and RL training runs.

## 1. Completed Today (Verified on `F1-RL-Sim`)

- **Unified codebase**: Combined 16-car defaults (`grid.CARS = 16`, `FULL_FIELD = 16`, `grand_prix.py` `cars=16`), `PIT_SIDE_M = 400.0` pit-entry rule, headless `race/roster.py` and `race/field.py`, Godot-free 3D viewer, `origin/main` (`5d0e249`: PR #4 async stepping, PR #5 trackside visuals, PR #6 `BrakingRoom`, PR #7 `rl/upgrades.py`, PR #9 `RULES.md` and real teams), PR #8 (`85dfe8f`: `FRONT_SHIFT = 0.29` dirty-air balance shift, `0.31 kg/km` fuel, `mguh_direct_power`), and PR #10 (`d78bef0`: opt-in `split_yaw`, opt-in `dirty_air_heating`, SC/VSC pit-loss discount, red-flag tyre-set guard, altitude air-density qualifying, RL evaluation/step-marks/randomisation/multi-seed tooling).
- **Bug Hunt #3 (`race/giving_way.py:path`)**: Stopped false blue-flag penalties on uncalm rule drivers and prevented returning `side` without storing it.
- **Bug Hunt #4 (`race/giving_way.py:_clear_side`)**: Excluded the lapping car's physical lateral side (`SIDE_M = 0.5` m) in addition to `expert.path[whom]`.
- **Bug Hunt #7 (`race/pitstops.py`, `race/red_flag.py`)**: Added `PitStops.closed` during `RED` so damaged cars are not re-logged every step in `pits.log`.
- **Bug Hunt #8 (`sim/weather.py:grip_in_water`)**: Removed nested division by speed inside Numba `@vectorize`; eliminated `divide by zero` and `overflow` RuntimeWarnings with `<= 1e-14` numerical difference.
- **Bug Hunt #9 (`rl/evaluate.py:load_policy`)**: Added inference-only `custom_objects` (`_zero_schedule`) for non-`ParallelAgent` SB3 classes; eliminated Windows `PosixPath` warnings across 6 live checkpoints (`apprentice`, `ppo`, `fasttd3`, `flashsac`, `sac`, `tqc`).
- **Bug Hunt #10 (`tests/test_red_flag.py`)**: Confirmed car 0 legitimately hits Spielberg Turn 3 hairpin apex (`s = 1377.23 m`, `v = 19.34 m/s`) at `restart + 25.0s`; updated assertion to `(race.sim.v > 15).all()`, `covered > 1000 m`, and `not race.pits.closed`.
- **16-car test fix (`tests/test_pitstops.py:156`)**: Updated `start_tyres()` from `cars=22` to `cars=16`.
- **Bug Hunt #6 (`tools/make_tyre_plans.py`, `src/f1sim/race/tyre_plans.py`)**: Changed linear fit to start at each tyre's peak-grip lap (`WARM_SEARCH = 15, FIT_LAPS = 15`) and skip paused `LasVegas`; regenerated all 23 active circuits, curing soft-outlives-hard inversions on Monza, MexicoCity, Montreal, and Monaco (`95 passed` across strategy, pitstops, compounds, simple car).
- **Battery-budget smoothing (`src/f1sim/sim/energy_plan.py`, `tests/test_battery_race.py`)**: Added `INCOME_SMOOTH = 0.5` exponential smoothing in `Budget.update` (reset on `renew()`), cutting Spielberg 9-lap charge oscillation from `0.0853` to `0.0263` (`peak MJ` `1.725..2.293`), and fixed `test_battery_race.py` lap-reset sampling (`peak = max(peak, deployed)`). Verified with `289 passed` across 20 core race/sim test files.
- **Diagnostic tools & reconciliation plan**: Synced `tools/race_event_log.py` and `tools/race_trace.py` from `origin/main` and added `docs/LOCAL_VS_GITHUB_PLAN.md` (`57` GitHub-only, `30` local-only, `77` modified).
- **3D viewer upgrade (`viewer/grand_prix.py`, `viewer/pages.py`)**: Added opt-in `--split-yaw` and `--dirty-air-heating` flags (default off), preserved `cars=16`, and surfaced `mguh_direct_power` (`MGU-H direct`) on the Engine telemetry page alongside `dirty_air` on the Race page. Live daemon running (`PID 16396`, `MainWindowHandle: 722880`).
- **Verification**: `331 passed` (17 physics/race/regression suites including `test_simple_car_unchanged.py`), `289 passed` (20 core race/sim suites including `test_battery_race.py`), `95 passed` (strategy/tyre-plan verification), `30 passed` (RL suites), `258 passed` (viewer/UI/trackside suites). Throughput: `138,050.6` car-steps/s default and `139,595.2` car-steps/s with `split_yaw=True, dirty_air_heating=True` (64 cars, Spielberg).

## 2. Prioritized Queue (Remaining Work)

### P0 — Repository & CI Hygiene
- [ ] **GitHub PR alignment**: Review and merge PR #10 and PR #8 (or replace with a single reconciled PR from `F1-RL-Sim` once the owner decides whether `data/pit_lanes/` stays local-only per `RULES.md`). Do not delete `F1-realism-pr` without the owner's approval.
- [ ] **Full pytest sweep**: Run all 124 test files in `tests/` (estimated 12 to 20 min) to catch any remaining `cars=22` or integration assumptions outside the 27 suites verified today.
- [ ] **Pre-existing ruff cleanup (optional)**: 3 `F841` unused locals in `src/f1sim/race/pitstops.py` and 6 `E731` lambdas in `control.py`, `evaluate.py`, `train.py`, and `test_runoff.py`.

### P1 — Measured Bugs & Strategy Fixes
- [ ] **Bug Hunt #1 & #2 re-measure**: Re-run the three full-distance races (`tools/race_event_log.py` on Monza, Spielberg, Silverstone, 16 cars) now that PR #6 (`BrakingRoom`), PR #8 (`FRONT_SHIFT = 0.29`), and Bug Hunt #3/#4/#6/#7/#8 are all active. Compare contacts, cars out, SC/VSC counts, and race duration against `docs/BUG_HUNT_2026-12-20.md`.
- [ ] **Rule driver weaving & edge step**: Investigate Spielberg `s = 2600..2800 m` weave (rear slip 2..10 deg) and Imola lap-1 `s ~ 1150 m` edge-rule step (`FEATURES.md` open items).
- [ ] **3D viewer dry-race `wet_grip` & pit-stop replay**: Confirm zero `RuntimeWarning` in live `out/viewer_latest.log`; consider adding pit-stop animation replay polish and dynamic barrier distances from `data/runoff` (`viewer/runoff_ground.py` currently draws fixed 17 m / 3.5 m barriers).

### P2 — RL Training & Evaluation Round
- [ ] **Equal-budget training sweep on frozen copy (`runs/_frozenN`)**: Run `rl/tune.py` (`racing_many`, 12 circuits excluding `Silverstone` and `Suzuka`) with `--upgraded --randomise` and multiple seeds (`--seeds`) for PPO, SAC, TQC, FlashSAC, FastTD3, and Apprentice (CrossQ stays excluded per `RULES.md`). Monitor laptop free RAM (each 4-process run uses ~2.2 GB; use cloud machines if < 2 GB free).
- [ ] **Unseen-circuit generalization check**: Evaluate every trained model on held-out `Silverstone` and `Suzuka` using `rl/evaluate.py` (now warning-free on Windows) and `rl/compare.py` (`at_equal_steps` at 100k / 250k / 500k marks).
- [ ] **Default-on promotion gate**: Only promote `split_yaw=True`, `dirty_air_heating=True`, or `--randomise` to default after multi-race sweeps confirm no regressions and trained drivers cope with them.

### P3 — Deep Physics & Track Data Upgrades
- [ ] **Corner geometry and road width data**: Spielberg, Monza, and Spa ideal laps are still 1.4 to 2.6% slower than real laps, while slow corners at Sakhir/Baku/Singapore/Jeddah are 9 to 23% too fast (`FEATURES.md`). Acquire higher-precision non-OpenF1-snapped track boundary/curvature sources before adjusting grip.
- [ ] **Compound life calibration on `SMOOTH` circuits**: `car/compounds.py` currently gives `70+` lap life for all 3 slicks at Monza and MexicoCity (`tools/check_tyres.py`). Re-fit wear/ageing cliff parameters against all 12 real races together if needed, plus optional Lusail 25-lap max-stint rule.
- [ ] **Per-wheel rotational dynamics, differential, tyre relaxation, wet grass & gravel trapping**: Explicitly deferred until public validation figures exist to constrain them.
- [ ] **Engine/cooling telemetry completeness**: Optionally expose `mguh_direct_power` directly in `src/f1sim/sim/telemetry.py` so non-`RaceSession` callers also receive it automatically.
