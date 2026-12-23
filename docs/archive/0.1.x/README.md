# Archive of 0.1.x: circuits, environment and basic car design

What was built before 0.2.0, with the pictures of that time. Nothing here describes the program as it is today; for that see the [README](../../../README.md) and the [changelog](../../../CHANGELOG.md).

**About the numbers and dates.** The project called itself 0.1.0 during this whole time. The numbers 0.1.1 to 0.1.6 were given afterwards, on 23 December 2026, one for each step that can be seen in the commits, dated in Indian time. The newest comes first. The first snapshot was committed as one piece, so the order in which the circuits, the environment, the first car and the first training runs were built before it is not recorded, and no dates are given for them.

## 0.1.6 (2026-12-21): documentation

- Documentation, MIT licence, contribution guide and the pictures below.
- The Godot viewer was removed. All 3D viewing runs on Ursina since then.

The first picture was made by an image generator for the README and does not show the simulator. All the others come from the program.

![Illustration of two cars side by side on a kerb, not from the simulator](images/hero-banner.jpg)

| | |
| --- | --- |
| ![Race window at Spielberg behind a Ferrari](images/race-spielberg.jpg) | ![Race window at Sakhir behind a Ferrari](images/race-sakhir.jpg) |
| Spielberg | Sakhir |
| ![Overview page of the telemetry](images/telemetry-overview.jpg) | ![Engine page of the telemetry](images/telemetry-engine.jpg) |
| Telemetry, overview | Telemetry, engine |
| ![Aero page of the telemetry](images/telemetry-aero.jpg) | ![Lap trace at Spielberg](images/telemetry-lap-trace.png) |
| Telemetry, aero | A lap at Spielberg from the 20 Hz log |

[![Film of an overtaking move at Spielberg](images/race-pov-preview.gif)](images/race-pov-battle.mp4)

![All circuits of 0.1.x](images/circuits-atlas.png)

![Architecture of 0.1.x](images/architecture.png)

## 0.1.5 (2026-12-21): mixed grids and aggressive racing

- Grids of 16 cars with two cars of each trained algorithm and four rule-based ones (`--mixed`).
- Harder racing (`--aggressive`), and a reward for training that favours it (`--race-focus`).
- Grid boxes, rubber on the road, DRS lines and brake boards.
- RL: a launcher for training in the cloud on Modal (`tools/cloud_train.py`).

## 0.1.4 (2026-12-21): teams

- Eight real teams with their colours and logos.
- Uneven grip on the left and right wheels turns the car (`split_yaw`), and dirty air heats the engine (`dirty_air_heating`). Both are optional.
- Pit stops behind a safety car cost less time, and qualifying knows the density of the air.

## 0.1.3 (2026-12-21): barriers and the first bug hunt

- Barriers, catch fences and advertising boards where they are mapped.
- Three races over the full distance to look for faults: [BUG_HUNT_2026-12-20.md](../../BUG_HUNT_2026-12-20.md).
- Drivers of the calibrated car leave room to brake behind the car ahead, and burn 0.31 kg of fuel per km instead of 0.34.
- RL: input normalisation, layer normalisation in the critics and three-step returns, all optional (`--upgraded`).

## 0.1.2 (2026-12-21): more circuits and seasons

- 23 of the 24 circuits of 2025 can be raced. Las Vegas is built but has no usable width.
- Run-off areas from OpenStreetMap, measured pit lanes, pit crews and red flags.
- Seasons, one weekend at a time, with parts that wear from round to round.
- RL: an environment in which a car trains among other cars.

## 0.1.1 (2026-12-20): full races and a calibrated car

- `f1-2025-calibrated`, with braking, power and drag corrected against real laps.
- Races of up to 22 cars with yellow flags, safety cars, blue flags and penalties, fuel and tyre saving, damage and failures.
- Four separate wheels, tyre pressure and engine temperature as options.
- Seven telemetry pages, a timing tower, and a car that a person can drive.

## 0.1.0 (2026-12-19): first snapshot

- 16 circuits at 1:1 scale, with height and banking where a source gives them: Monza, Silverstone, Spa, Suzuka, Melbourne, Catalunya, Budapest, Spielberg, Sakhir, Yas Marina, Montreal, Austin, Monaco, Singapore, Jeddah and Baku.
- A headless simulator with a compiled step, and a separate 3D viewer that only reads from it.
- Two cars: `f1`, a simple point-mass car, and `f1-2025`, fitted to real laps, with optional tyre wear, ride height, power-unit modes, rain and wind.
- Qualifying, parc fermé, pit stops with strategy, and points.
- RL: one Gymnasium environment for PPO, SAC, TQC, CrossQ, FlashSAC, FastTD3 and an apprentice that learns from an expert, all with the same training time.
- An experimental second viewer in Godot, removed in 0.1.6.

| | |
| --- | --- |
| ![Training live at Spielberg, with crash rate and telemetry](images/training-live.jpg) | ![Training live at Yas Marina](images/yas-marina.jpg) |
| Training live at Spielberg | Training live at Yas Marina |

![Twelve of the circuits from above](images/circuits.jpg)

## The original notes of 0.1.0

These are the notes as they stood in the changelog, from before the steps had numbers.

Initial documented baseline release (work in progress).

#### Added
- Live in-sim pit-wall telemetry screenshots (`telemetry-overview.jpg`, `telemetry-engine.jpg`, `telemetry-aero.jpg`) and a real 20 Hz Spielberg flying-lap trace chart (`telemetry-lap-trace.png`).
- End-to-end documentation suite covering `docs/README.md`, `docs/GETTING_STARTED.md`, `docs/TELEMETRY.md` (all 158 modelled channels and 13 placeholders), `docs/TRAINING.md`, and `docs/ARCHITECTURE.md`.
- `THIRD_PARTY_LICENSES.md`, `CONTRIBUTING.md`, and standard MIT `LICENSE`.
- Visual assets: `hero-banner.jpg`, `race-spielberg.jpg`, `race-sakhir.jpg`, `circuits-atlas.png`, and `architecture.png`.
- Multi-algorithm 16-car grid mode (`--mixed`) mixing all six trained algorithms (2 seats each) with 4 rule-based baseline cars.
- Opt-in aggressive racing style (`--aggressive`) and RL reward profile (`--race-focus`) with tighter pack starts, battle bonuses, and pedal-jerk penalties.
- Modal remote cloud training launcher (`tools/cloud_train.py`) covering 30 tuning runs and 18 multi-seed final runs across 12 circuits.
- Track visual details: 16-car starting grid U-brackets, rubbered-in racing groove, DRS activation lines, and 150, 100, and 50 m brake boards.
- Opt-in `split_yaw` torque and `dirty_air_heating` radiator intake rise flags in `viewer/grand_prix.py`, plus `MGU-H direct` telemetry on the Engine page.

#### Changed
- Rewrote `README.md` with natural engineering prose, version `0.1.0` work-in-progress status, and a dedicated realism and physics breakdown (slipstream, dirty air, tyre degradation, weather, aero, ERS, brakes, and race control).
- Smoothed battery income budgeting (`INCOME_SMOOTH = 0.5` in `sim/energy_plan.py`), reducing Spielberg 9-lap charge oscillation from `0.0853` to `0.0263`.
- Fixed `tools/make_tyre_plans.py` to fit wear after tyre warm-up peak grip, removing soft-outlives-hard inversions on Monza, MexicoCity, Montreal, and Monaco.
- Updated `pyproject.toml` metadata with README, licence, keywords, classifiers, and repository URLs.

#### Fixed
- Converted `lap.time`, `lap.sectors`, and `lap.standing` to native Python types in `src/f1sim/sim/telemetry.py` so `--log` lap events serialize cleanly to `events.jsonl`.
- Prevented false blue-flag penalties on uncalm rule drivers and excluded the lapping car's physical side in `race/giving_way.py`.
- Stopped red-flag damage pit-call spam in `race/pitstops.py` and `race/red_flag.py`.
- Removed divide-by-zero and overflow warnings from `wet_grip` in `sim/weather.py`.
- Added inference-only `custom_objects` in `rl/evaluate.py` so Linux-trained SB3 checkpoints load cleanly on Windows without `PosixPath` warnings.

#### Removed
- Removed legacy secondary 3D viewer, exporters, and internal notes from the repository. All 3D viewing now runs on Ursina.
