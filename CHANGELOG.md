# Changelog

All notable changes to F1 RL Sim are recorded here in reverse chronological order. The project is currently under active development at version `0.2.0`. Every future feature, fix, or breaking change goes under `[Unreleased]` first.

## [Unreleased]

Planned:

- Retrain all six active RL algorithms across 12 circuits on Modal so models drive without falling back to rules on unseen tracks.
- Follow the opt-in car physics roadmap in `docs/CAR_PHYSICS_ROADMAP_2026-12-21.md` and RL roadmap in `docs/CLOUD_RL_PLAN_2026-12-21.md`.

## [0.2.0] - 2026-12-23

The car, the circuits, the racing and the race window, checked against real data. New physics is for `f1-2025-calibrated` and `f1-2026`;
`f1` and `f1-2025` drive as in 0.1.0. Models trained on `f1-2025-calibrated` before this version learned an older car.

- `f1-2025-calibrated` (and `f1-2026`): published downforce and load sensitivity, tyre friction fitted again (x 0.85). Ideal laps are 1.3% faster than real on 23 circuits (2.9% before), driven laps 0.1% on eight (1.8%); slow corners 9% too fast (13%). Tyre wear and pit plans fitted again (`docs/CALIBRATION.md`).
- Race window: synthesised sound (engine note follows rpm, tyres, wind, other cars with Doppler), track map, steering wheel with pedals, a season to play round by round (`--season`), and a key list that is made from the keys themselves (`H`); every simulated telemetry channel is on a page again. `--drive` with 16 other cars now says that 15 is the most instead of crashing.
- Race window: a sculpted 2025 car with a flap that opens and brakes that glow, the safety car on track, television and helicopter cameras (`C`), night races under floodlights, sun shadows, smoke and sparks, and `--quality low|medium|high` (`Q`). Pictures only; GPU speed is not measured.
- Tyres (`f1-2025-calibrated` only): wear of 20 circuits now follows a real dry race each (12 before), tested by `tools/check_tyres.py` on 42 tyres, 36 in the measured range (24 before); new `tools/fit_tyre_roads.py`; pit wall plans in each circuit's own weather. Single brake discs with telemetry; opt-in lock-ups (`Realism(lock_ups=True)`).
- New driver for `f1-2025-calibrated` and `f1-2026`: steers by front-tyre slip, plans with the car's real limits and practises every braking and exit; alone it laps within -0.6 to +1.5% of the ideal lap on eight circuits (was +4.8 to +6.5%). `tools/measure_driver.py` measures it.
- Opt-in weekends of the eight teams (`python -m f1sim.season new --teams`): cars fitted to 2025 and checked on held-out circuits, practice and set-ups, qualifying on a shared road with sets of tyres, a formation lap, and a safety car queue that closes up before a rolling restart (`docs/TEAMS.md`).
- Engine power by rpm with the FIA fuel-flow line, and a battery that fades out along a straight while the MGU-H feeds the motor (`f1-2025-calibrated` races); `tools/check_power.py` judges both against real laps.
- Opt-in: fuel that moves the weight (`fuel_tank`), damage on the side that was hit (`sided_damage`), and a body that rolls over a kerb under one side (`body_roll`), all in `all_effects`.
- New car `f1-2026`: 350 kW motor with speed taper and override, no MGU-H, 400 kW engine, wings that open on every straight, 768 kg, smaller car and tyres (`car/rules_2026.py`, `sim/motor_2026.py`); `tools/check_2026.py` compares it with the poles of 2026.
- Pit strategy: a stop is priced with the traffic it drops the car into, the sets left and the safety car counted once; an extra stop must gain 3 s, nobody stops twice in one slow-down without damage or a change of weather, and Lusail has its 2025 limit of 25 laps a set.
- Lapping: slow cars no longer cross the road in front of a much faster one, and the faster one sees them coming (`race/closing.py`); `tools/lapping_study.py` measures it. `tools/race_trace.py` and `tools/race_event_log.py` use 16 cars, `--cars` / 4th argument for others.
- Added `python -m f1sim.realism` (`f1sim-realism`): every error of `f1-2025-calibrated` against real data on all 23 circuits, with a limit, a source and the resolution of each figure.
- Fixed `validate_corners` and `validate` for `f1-2025-calibrated`: they judged it on a slower line without circuit wings (Monza 82.74 s, now 78.15 s; real 78.79 s). `--line curvature` keeps the old way.
- Road edges of ten circuits now vary along the lap and come from maps and older surveys, height of Austin and Miami from public lidar, and the ideal lap between walls keeps the whole car inside the lines.
- Beside the road (`f1-2025-calibrated` only): gravel that traps slow cars, wet grass, gravel and kerbs, FIA kerb profiles by corner shared by physics and viewer (`data/runoff/kerbs.json`), published barriers (`walls.json`) and bumps at published places (`bumps.json`).
- Pit lanes of 22 circuits from OpenStreetMap are in the repository (`data/pit_lanes_osm`, ODbL) and used where the measured ones are missing; limit lines and boxes there are estimates. `tools/build_pit_lanes.py --map-only` makes them without OpenF1.
- Races of rule-based drivers need 30 to 40% less processor time, with the same numbers to the bit.
- Fixed: a car leaving the pit lane stopped dead (50 m/s to 0 in one step) when the road beside it was taken, and the next one ran into it; it now joins in time with the road (`race/pit_exit.py`).
- `f1-2025-calibrated` races: a driver dives for a corner only from 0.12 s behind, not 0.26 s, which never worked; a car on a flat tyre is brought home at 45 m/s at most.
- Fixed (`f1-2025-calibrated` races): cars that rejoin from the pits no longer run off in the first corner (Budapest, Singapore), the line goes round the last hairpin of Shanghai instead of across its inside, a car that breaks down is passed instead of followed until it stands, and no path change ends in a braking zone. Track-limit calls in 3-lap races of 16 cars: Shanghai 80 -> 0, Budapest 13 -> 0, Singapore 11 -> 0.
- Fixed (`f1-2025-calibrated`): a driver no longer changes to a line that leads it off the road, and sees in every bend, not only before one, that the path of a car beside comes into its own.
- Fixed: a lapped car went back to the racing line in front of a car 15 m behind it (Spielberg, turn 6); the pit asphalt had teeth where a lane bends towards the road (Yas Marina).
- Added a 30 fps Spielberg 3D viewer POV overtaking video (`docs/images/race-pov-battle.mp4`, `1280x720`, `7.65 MB`) and inline animated README preview (`docs/images/race-pov-preview.gif`, `640x360`, `4.29 MB`) linked from `README.md`.

## [0.1.0] - 2026-12-21

Initial documented baseline release (work in progress).

### Added
- Live in-sim pit-wall telemetry screenshots (`telemetry-overview.jpg`, `telemetry-engine.jpg`, `telemetry-aero.jpg`) and a real 20 Hz Spielberg flying-lap trace chart (`telemetry-lap-trace.png`).
- End-to-end documentation suite covering `docs/README.md`, `docs/GETTING_STARTED.md`, `docs/TELEMETRY.md` (all 158 modelled channels and 13 placeholders), `docs/TRAINING.md`, and `docs/ARCHITECTURE.md`.
- `THIRD_PARTY_LICENSES.md`, `CONTRIBUTING.md`, and standard MIT `LICENSE`.
- Visual assets: `hero-banner.jpg`, `race-spielberg.jpg`, `race-sakhir.jpg`, `circuits-atlas.png`, and `architecture.png`.
- Multi-algorithm 16-car grid mode (`--mixed`) mixing all six trained algorithms (2 seats each) with 4 rule-based baseline cars.
- Opt-in aggressive racing style (`--aggressive`) and RL reward profile (`--race-focus`) with tighter pack starts, battle bonuses, and pedal-jerk penalties.
- Modal remote cloud training launcher (`tools/cloud_train.py`) covering 30 tuning runs and 18 multi-seed final runs across 12 circuits.
- Track visual details: 16-car starting grid U-brackets, rubbered-in racing groove, DRS activation lines, and 150, 100, and 50 m brake boards.
- Opt-in `split_yaw` torque and `dirty_air_heating` radiator intake rise flags in `viewer/grand_prix.py`, plus `MGU-H direct` telemetry on the Engine page.

### Changed
- Rewrote `README.md` with natural engineering prose, version `0.1.0` work-in-progress status, and a dedicated realism and physics breakdown (slipstream, dirty air, tyre degradation, weather, aero, ERS, brakes, and race control).
- Smoothed battery income budgeting (`INCOME_SMOOTH = 0.5` in `sim/energy_plan.py`), reducing Spielberg 9-lap charge oscillation from `0.0853` to `0.0263`.
- Fixed `tools/make_tyre_plans.py` to fit wear after tyre warm-up peak grip, removing soft-outlives-hard inversions on Monza, MexicoCity, Montreal, and Monaco.
- Updated `pyproject.toml` metadata with README, licence, keywords, classifiers, and repository URLs.

### Fixed
- Converted `lap.time`, `lap.sectors`, and `lap.standing` to native Python types in `src/f1sim/sim/telemetry.py` so `--log` lap events serialize cleanly to `events.jsonl`.
- Prevented false blue-flag penalties on uncalm rule drivers and excluded the lapping car's physical side in `race/giving_way.py`.
- Stopped red-flag damage pit-call spam in `race/pitstops.py` and `race/red_flag.py`.
- Removed divide-by-zero and overflow warnings from `wet_grip` in `sim/weather.py`.
- Added inference-only `custom_objects` in `rl/evaluate.py` so Linux-trained SB3 checkpoints load cleanly on Windows without `PosixPath` warnings.

### Removed
- Removed legacy secondary 3D viewer, exporters, and internal notes from the repository. All 3D viewing now runs on Ursina.
