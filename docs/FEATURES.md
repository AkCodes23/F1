# Feature build, started 2026-12-19

Features chosen for the realism build, developed side by side. Each group owns its files; nobody edits another group's files.
Shared files (`sim/batch.py`, `sim/dynamics.py`, `sim/kernel.py`, `sim/telemetry.py`, `viewer/session.py`,
`viewer/race.py`, `pyproject.toml`) belong to the integrator.

## Rules for every group
1. Off by default. Without the feature, every existing result stays bit-identical: trained drivers depend on it.
2. New physics joins through `src/f1sim/sim/effects.py` (subclass `Effect`), never by changing the compiled step.
   `cond` columns: grip_front, grip_rear, extra_mass, power, brake_front, brake_rear, drag, lift_front,
   lift_rear, slope, bank, heave (m/s^2, + presses the car down).
3. Every number is marked [R] published (with its source), [M] measured, [P] physics, [F] fitted or [E] estimate.
4. Frozen dataclasses for parameters, with validation in `__post_init__`. Arrays over cars, no Python loop per car
   in a control step. Files under 400 lines, functions under 50. Tests in pytest, arrange-act-assert.
5. At most 25% slower with all effects on.
6. Compound numbers: SOFT 0, MEDIUM 1, HARD 2, INTERMEDIATE 3, WET 4 (`car/condition_params.py`).

## Groups
| Group | Features | Files it owns |
|---|---|---|
| Tyres and strategy | compounds, graining, warm-up, pit strategy | `car/condition*.py`, `race/strategy.py`, `tests/test_condition.py`, `tests/test_compounds.py`, `tests/test_strategy.py` |
| Suspension and aero | ride height, balance, pitch, roll, kerbs, porpoising, floor stall | `sim/ride.py`, `tests/test_ride.py` |
| Weather and track | rain, drying line, wind and gusts, rubber, marbles | `sim/weather.py`, `tests/test_weather.py` |
| Power unit and brakes | engine modes, ERS modes, brake-by-wire, brake bias | `sim/power_unit.py`, `tests/test_power_unit.py` |
| Rules | qualifying format, parc ferme, points | `race/weekend.py`, `race/points.py`, `tests/test_weekend.py`, `tests/test_points.py` |
| Validation | corner-by-corner speed traces, pedals and steering against real laps | `validate_corners.py`, `validate_traces.py`, `tests/test_validate_corners.py`, `tools/fetch_fastf1.py` |
| Presentation | Godot viewer, TV cameras, timing tower, replays, original liveries | `godot/`, `viewer/godot_export.py`, `viewer/godot_stream.py`, `viewer/liveries.py`, `viewer/replay.py`, `viewer/capture.py`, `tests/test_replay.py`, `tests/test_godot_*.py`, `tests/test_liveries.py` |

## Accepted when
Filled in per group with its checks. Validation runs one group at a time, once no training is running.

Decided 2026-12-19: porpoising is optional and off by default; telemetry checks use OpenF1, because FastF1's data
needs an F1 TV account; steering angles are not published, so steering is only ever estimated. The full car with
every effect must reach 25,000 car-steps per second; each effect is timed on its own.

Joined so far (2026-12-19): all effects together (`tests/test_effects_together.py`), wet grip fitted to the published
crossovers and shared with the strategy (`tests/test_wet_crossovers.py`), pit stops (`race/pitstops.py`), grid order,
laps at the flag and fastest lap in `Race`, drivers that judge a wet road, `--godot` and `--record` in the viewers.
Open: speed of each effect, gusts of 4 m/s throw the simple test driver off, 3 of 8 expert cars retired in a rain race,
pit-lane starts, pit stops in the replay picture, set-up names of parc ferme.

Telemetry (2026-12-19): an effect lists its channels in `channels()`, a race in `race/telemetry.py`; `viewer/pages.py`
says what each page of the panel shows and hides what is not computed. Every effect at once, with all pages:
`python -m f1sim.viewer.grand_prix --track Spielberg --cars 22 --laps 10` (also `--rain`, `--wind`).
Not simulated, so not shown: single wheels, tyre pressure, engine temperature. Open: the race test of
`tests/test_telemetry_pages.py` and the first picture of the pages, once memory is free.
