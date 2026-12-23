# Changelog

All notable changes to F1 RL Sim are recorded here in reverse chronological order. The project is currently under active development at version `0.2.0`. Every future feature, fix, or breaking change goes under `[Unreleased]` first.

## [0.2.5] - 2026-12-23

The car of 2026 races.

### Added
- Races of 16 cars of 2026, in the window with `python -m f1sim.viewer.grand_prix --car f1-2026 --cars 16`: weather, pit stops, damage, safety cars, tyres and fuel as for the corrected car. There are no battery modes for a person who drives it yet.

### Fixed
- Cars of 2026 spun in slow corners from the second lap on. Their motor does most of the rear braking and leaves the rear discs cold, and the model counted that as weak rear brakes. 78 of 80 cars now finish races of 6 to 8 laps at Spielberg, Monza and Budapest. In a trial before the fix all 8 cars went out.
- The rule-based driver practises the car of 2026 with everything that a race simulates. The first race at a circuit takes a few minutes longer for that.
- The car of 2026 no longer recharges on the straights with charge to spare: its battery works at about 30 to 60% instead of 70 to 80%.

## [Unreleased]

### Added
- `python -m f1sim.realism.stops` and `python -m f1sim.calibrate --brakes`: stops of up to 14 real cars per circuit, timed against the car's ideal lap, and the braking force they ask for.
- Thin air cools the engine and the brake discs less (`Weather.cooling`): 20% less in Mexico City. Teams open the bodywork to make up for it, which costs up to 1.5% more drag. `f1-2025-calibrated` only.
- A side wind carries slipstream and dirty air off the line of the car ahead (`race/wake.py`, `Race.wake_wind`). `f1-2025-calibrated` only.
- Start lights in the race window: five columns of lamps on the gantry come on a second apart and go out together, for the start and for a restart after a red flag. A panel at the top shows the same lights from every view, then the reaction time of the car you follow (`viewer/start_lights.py`). No panel covers the lamps from behind or on board any car on the grid; for that the timing tower has no columns of gaps until the lights go out.
- Rule-based drivers manage their battery (`race/battery.py`): about half full in free air, spent down to 20% in a fight and slowly filled again, and empty at the flag. Before, cars carried it round 75 to 85% full. `f1-2025-calibrated` and `f1-2026` only.
- Driving help for a person with keys or a gamepad (`J`: standard, expert or off, `viewer/driving_help.py`). Standard keeps throttle, brakes and steering within the grip of the tyres and catches small slides. The car and the other drivers are unchanged.
- `Enter` pauses a race.

### Changed
- `G` hands a rolling car over softly: its driver keeps it until your first key and then lets go within half a second. The view moves behind the car if it was a television one.
- While you drive, `R` and `Esc` have to be pressed twice, and `Tab`, `Q`, `,` and `.` do nothing.
- The start gantry stands 28 m after the start line, before the car on pole. It stood at the finish line, which at 18 circuits lies up to 323 m behind the front of the grid.
- Windows wider than 16:9 show more at the sides from behind and on board a car. They used to cut off the top of the picture.
- `f1-2025-calibrated` and `f1-2026` brake 7% less hard (`brake_grip` 0.80 -> 0.74). Stops of many cars were 5 to 9% too short and are now 1 to 4% too short. On the single reference laps, braking from 260 to 160 km/h is now 5% too long. See `docs/CALIBRATION.md`.
- Tyre wear per circuit and the pit wall's tyre plans are fitted again to the same races for the new brakes; 35 of 42 losses stay inside the measured range.
- The realism report gives no verdict on the hardest braking any more: one lap at 4 samples a second cannot show it.
- README pictures of Spielberg, Sakhir, Montreal and Monaco are ray-traced in Blender from the simulator's cars, circuits and race positions, with light and landscape added; a studio picture of the car is new. The film, the pit stop, the onboard view and the telemetry pages stay frames of the race window.

Models trained on these cars before this change learned stronger brakes. `f1` and `f1-2025` drive exactly as before.

### Fixed
- An attack no longer changes the battery mode that you chose with `E`, and a car taken over in the middle of one does not stay at full power.

### Planned

- Fix the practice step of the rule-based driver (see the known gaps of 0.2.0) and measure every circuit again.
- Car engineering: aerodynamics, brakes and power unit.
- Retrain all six active RL algorithms across 12 circuits on Modal so models drive without falling back to rules on unseen tracks.
- Follow the opt-in car physics roadmap in `docs/CAR_PHYSICS_ROADMAP_2026-12-21.md` and RL roadmap in `docs/CLOUD_RL_PLAN_2026-12-21.md`.

## [0.2.0] - 2026-12-23

New physics applies to `f1-2025-calibrated` and the new `f1-2026`. `f1` and `f1-2025` drive exactly as in 0.1.0. Models trained on `f1-2025-calibrated` before this version learned an older car and need new training.

### Added
- `f1-2026`, a car to the 2026 rules: 350 kW motor with speed taper and override, no MGU-H, 400 kW engine, wings that open on every straight, 768 kg. `tools/check_2026.py` compares it with the 2026 poles.
- `python -m f1sim.realism`, which reports every error of `f1-2025-calibrated` against real data on 23 circuits, with a limit and a source for each figure.
- Team weekends (`python -m f1sim.season new --teams`): eight cars fitted to 2025, practice, set-ups, qualifying on a shared road, a formation lap and a rolling restart. See `docs/TEAMS.md`.
- A driver for the two newer cars that steers by front-tyre slip and practises every braking zone and corner exit. Alone, it laps within -0.6 to +1.5% of the ideal lap on eight circuits; the old driver was 4.8 to 6.5% slower. `tools/measure_driver.py` measures it.
- Gravel that traps slow cars, wet grass, FIA kerb profiles, published barriers and bumps (`data/runoff`).
- Pit lanes of 22 circuits from OpenStreetMap (`data/pit_lanes_osm`, ODbL), used where measured ones are missing. Their limit lines and boxes are estimates.
- Race window: sound, track map (`O`), steering wheel (`I`), season mode (`Y`, `--season`), key list (`H`), safety car, television and helicopter cameras (`C`), night races, smoke, sparks, and `--quality low|medium|high` (`Q`).
- Single brake discs with telemetry.
- Opt-in effects: fuel that moves the weight (`fuel_tank`), damage on the side that was hit (`sided_damage`), body roll over a kerb (`body_roll`) and lock-ups (`Realism(lock_ups=True)`).
- `tools/check_power.py`, `tools/fit_tyre_roads.py` and `tools/lapping_study.py`.
- README pictures of Monaco, night races, rain, a pit stop and the onboard view, and a 20 s film of Spielberg, Sakhir and Singapore (`docs/images/race-pov-battle.mp4`). `tools/readme_pictures.py` and `tools/readme_charts.py` make the pictures, the film's frames and the charts again.

### Changed
- Downforce and load sensitivity follow published figures, and tyre friction is fitted again (x 0.85). Ideal laps on 23 circuits are 1.3% faster than real ones, against 3.4% in 0.1.0. Slow corners are 6% too fast, against 13%.
- Tyre wear follows a real dry race on 20 circuits, up from 12. Losses fall inside the measured range for 35 of 42 tyres, up from 24.
- Engine power follows engine speed and the FIA fuel-flow line. The battery fades along a straight while the MGU-H feeds the motor.
- Road edges of ten circuits vary along the lap. Heights of Austin and Miami come from public lidar.
- Pit strategy prices traffic, the tyre sets left and the safety car once. An extra stop must gain 3 s, and Lusail has its 2025 limit of 25 laps a set.
- Drivers dive for a corner from 0.12 s behind instead of 0.26 s, which never worked. A car on a flat tyre drives home at 45 m/s at most.
- Races of rule-based drivers need 30 to 40% less processor time, with identical results.
- `tools/race_trace.py` and `tools/race_event_log.py` use 16 cars by default.
- All other README pictures show this version. The lap chart, circuit overview and architecture diagram are SVG files drawn from the simulator.

### Fixed
- Slow cars crossed the road in front of a car that was lapping them, or returned to the racing line too early (`race/closing.py`).
- A car leaving the pit lane stopped dead when the road beside it was taken (`race/pit_exit.py`), and could run off in the first corner after it.
- The racing line cut the inside of the last hairpin of Shanghai.
- Cars followed a broken-down car until it stopped, then pushed it. They now pass it.
- Drivers changed to a line that led off the road or into a braking zone, and missed cars beside them in long bends.
- `validate` and `validate_corners` judged `f1-2025-calibrated` on a slower line without circuit wings. `--line curvature` keeps the old way.
- `--drive` with 16 other cars crashed; it now says that 15 is the most.
- Pit asphalt had teeth where a lane bends towards the road (Yas Marina).
- Tests that need private lap data are skipped when it is missing, and `pytest` starts from a clean clone.

### Known gaps
- Rule-based drivers brake to about 255 km/h in races in a bend at Spielberg (about 1,050 m) that is flat out at over 300. Their practice (`sim/practice.py`) lowers the grip of a bend when the next corner goes wrong, whatever was tried in the bend itself. Other circuits are probably affected.
- Slow corners are too fast, most of all at Sakhir. The hardest braking is 7% too weak.
- Cars overtake 1.4 times per 100 car-laps, against 3.2 in real races.
- Las Vegas cannot be raced, and banking is incomplete.
- The window reports 16x anti-aliasing at every quality level on an NVIDIA laptop card, although `low` asks for none.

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
