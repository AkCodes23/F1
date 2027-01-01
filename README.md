# F1 RL Sim

By [AkCodes23](https://github.com/AkCodes23). Copyright © 2026 AkCodes23. No commercial use without permission ([licence](#licences-and-notices)).

> **Version 0.3.1 (currently under active development).** Core physics, telemetry logging, race control, and the 3D viewer work today and the car is frozen, while cloud RL training and the public API are still changing. Expect breaking changes before 1.0. The 0.2.x versions improved the simulator and the car; [version 0.3 is work on the drivers](#versions-and-roadmap), first the rule-based ones, then reinforcement learning.

![An Aston Martin on the kerb and an Alpine beside it at Spielberg in low evening sun, a full grandstand and mountains behind](docs/images/hero-banner.jpg)

<sub>Ray-traced in Blender from the simulator's own cars and circuit, at a moment of a simulated race. Mountains, woods and evening light were added for the picture. [The race window itself](#live-racing-and-telemetry) is shown further down.</sub>

F1 RL Sim is a headless Formula 1 physics and reinforcement-learning simulator with a separate Ursina 3D viewer. You can train driving agents across real-scale circuits at more than 100,000 car-steps per second, drop them into 16-car races with pit stops and race control, and inspect every physics channel live on a pit-wall telemetry panel or in 20 Hz CSV logs.

The simulation core depends only on NumPy, SciPy, Numba, and Gymnasium. The 3D viewer reads state across a strict one-way boundary, so training and batch evaluation never pay rendering overhead.

## Live racing and telemetry

In a race window, trained algorithms share a 16-car grid alongside rule-based baseline cars. Toggle the pit-wall panel with `T` to inspect ten live telemetry pages, or log every channel to disk with `--log`.

[![Film of a fight at Monza: a Mercedes and a Ferrari side by side out of the first chicane, then the Mercedes pulls ahead](docs/images/race-monza-duel.webp)](docs/images/race-monza-duel.mp4?raw=true)

A fight for fifth place on the last lap of a simulated race of 16 cars at Monza. The Mercedes runs beside the Ferrari through the first chicane, takes the place on the way out and is clear before the second. Places, gaps, speeds and engine sound come from the simulation. The pictures are ray-traced in Blender like the one at the top, with light and trees added. The picture above plays the whole film without sound. [Download it with sound (44 s, 1280x720, 9.5 MB)](docs/images/race-monza-duel.mp4?raw=true).

This is the race window itself, which draws in real time:

![Race window at Singapore at night behind a McLaren: timing tower, track map with every car, a drawing of the car that shows damage, steering wheel with gear, speed and battery, tyre temperatures](docs/images/race-night.jpg)

| | |
| --- | --- |
| ![Grid at Monza with all five red lights on, McLaren in front, Mercedes and Red Bull ahead](docs/images/race-start-lights.jpg) | ![Onboard with a McLaren at 228 km/h through Singapore at night](docs/images/race-onboard.jpg) |
| All five lights on at Monza | Onboard in Singapore, 0.5 s behind an Alpine |

![A McLaren in its box with the whole crew at work](docs/images/race-pit-stop.jpg)

These pictures are frames of the race window; `tools/readme_pictures.py` takes the pictures again. `I` shows the steering wheel, `O` the track map, and `H` lists every key. While you drive, your keys are shown on the right.

### Gallery

![A Mercedes in a dark studio, seen from the front left](docs/images/car-studio.jpg)

| | |
| --- | --- |
| ![A McLaren leads a Ferrari at Spielberg in low sun, snowy mountains behind](docs/images/race-spielberg.jpg) | ![A Ferrari and a McLaren on the main straight of Sakhir at night](docs/images/race-sakhir.jpg) |
| Spielberg in evening sun | Night race at Sakhir |
| ![A Ferrari in the rain in Montreal, tail lights mirrored on the wet road and spray behind the cars](docs/images/race-rain.jpg) | ![An Alpine and a Mercedes side by side at the first corner of Monaco](docs/images/race-monaco.jpg) |
| Rain and spray in Montreal | First corner in Monaco |

These five are ray-traced in Blender like the picture at the top: the cars, circuits and race positions are the simulator's, while light, sky, trees and spray are made for the picture. The race window looks simpler because it draws in real time.

### In-sim pit-wall telemetry

Every physics effect registers its own telemetry channels. In a full race on `f1-2025-calibrated`, the simulator exposes more than 160 live channels across 18 groups (motion, driver inputs, aero, brakes, four-corner tyres, ERS, power unit, cooling, weather, damage, and race state). Channels that nothing computes yet stay explicitly blank under `not_modelled` in `channels.json` rather than showing invented values.

![Overview page onboard a Ferrari at Monza, a pack of cars ahead: speed, throttle and brake, steering, G traces and the G-G circle](docs/images/telemetry-overview.jpg)

| | |
| --- | --- |
| ![Engine page behind an Aston Martin at Suzuka: battery, motor power, power at the wheels and engine speed](docs/images/telemetry-engine.jpg) | ![Aero page with a Mercedes and a Ferrari nose to tail at Sakhir: downforce, drag, aero balance and ride height](docs/images/telemetry-aero.jpg) |
| Engine and battery, Suzuka | Aerodynamics, Sakhir |

![Tyre page behind a Mercedes on the kerb at Spa: surface and core temperature, wear and grip used, front and rear](docs/images/telemetry-tyres.jpg)

### Logged flying lap analysis

Below is a flying lap of version 0.2.0 at Spielberg, one car alone in a race, read straight from its 20 Hz log (`69.64 s`, `299 km/h` top speed, `-4.0 g` peak braking, `4.2 g` sideways held for a quarter of a second, `32.4 kN` most downforce and `1.52 MJ` from the battery). The dip at about 1,050 m is a known fault of the rule-based driver: the bend there is flat out for a real car and for the same driver outside a race. See [docs/TELEMETRY.md](docs/TELEMETRY.md) for the channel catalog, sample CSV and JSONL output, the binary `.f1replay` layout, and the Python API.

![Logged 20 Hz Spielberg flying lap of version 0.2.0: speed, pedals, downforce, ride height, electric power and battery against distance](docs/images/telemetry-lap-trace.svg)

## Realism and physics

The calibrated car (`f1-2025-calibrated`) models a ground-effect Formula 1 car over a stint and in traffic. In a bare `BatchSim` all of its effects are off, so benchmarks stay comparable. Races and seasons switch on the effects that real data can check. Effects with an estimated size stay opt-in. [docs/FEATURES.md](docs/FEATURES.md) marks every number as published, measured, physics, fitted or estimated.

- **Slipstream and dirty air.** Cars running in another car's wake save drag on straights and lose downforce in corners. Wake loss shifts aero balance forward (`FRONT_SHIFT = 0.29`), making mid-corner front and rear grip behave differently in traffic. An optional `--dirty-air-heating` flag adds up to `35 C` of radiator intake air temperature rise in full wake.
- **Tyre degradation, temperature, and compounds.** Supports the 2025 `C1` to `C6` slick nominations per circuit alongside intermediate and wet tyres. Each axle tracks surface and core temperatures (fitted to a measured lap of a real car, with the heat of flexing), warm-up, cold-sliding graining, thermal ageing, and a wear cliff. Four-wheel simulation splits load, wear, and both temperatures across FL, FR, RL, and RR, and models pressure growth and flat spots. Wear follows real dry races of 20 circuits.
- **Track evolution and weather.** Sessions build up a rubbered-in racing groove with higher grip and deposit loose marbles off line. Rain adds standing water that clears along the driven line, uses Pirelli-fitted wet and intermediate crossover curves, and includes wind direction, gusts, and crosswind side push.
- **Aerodynamics, DRS, and ride height.** Uses per-circuit wing levels, real-lap DRS activation zones with flap travel lag (`0.15 s` open, `0.10 s` close), yaw aero loss above `3.0 deg`, heave and pitch suspension over FIA kerb profiles and road bumps, gravel that traps slow cars, ground-effect floor sensitivity, plank contact load, and opt-in porpoising.
- **Power unit, ERS, and fuel.** Combines a combustion engine whose power follows its speed and the FIA fuel-flow line with a `120 kW` MGU-K (`4 MJ` per lap deploy limit, `2 MJ` per lap braking harvest limit) and `54 kW` MGU-H direct turbine-to-motor feed. Models selectable engine and battery modes, turbo spool lag, coolant thermal derating, and `0.31 kg/km` fuel burn that reduces car mass through a race.
- **Carbon-carbon brakes and damage.** Tracks front and rear disc temperatures with cold and hot fade curves, configurable brake bias (`40%` to `80%`) and migration, brake-by-wire lag and fault modes, contact damage by crash energy and by the part that was touched (wing, floor, wheel, tyre), kerb suspension wear, and random mechanical failures.
- **Race craft and race control.** Includes standing starts with reaction and clutch launch modeling, overtaking and defensive lines, pit stops and undercut/overcut strategy, yellow, double-yellow, and blue flags, virtual safety cars, full safety cars, red flags with tyre-set rules, and all-four-wheels-off track limits.

## What is included

- **23 active circuits out of 24 built.** Every track sits at 1:1 scale with elevation, banking, DRS zones, and OpenStreetMap-derived run-off and barriers where mapped. Road edges vary along the lap; `data/tracks_v2/widths.json` says for ten of them stretch by stretch what is measured, derived or estimated. Las Vegas is built and waits for better road width data.
- **Four car models.** `f1` is a fast point-mass car for quick tests. `f1-2025` is a dynamic car fitted to real laps. `f1-2025-calibrated` adds circuit wing levels and calibrated drag, power, braking, and tyre grip ([docs/CALIBRATION.md](docs/CALIBRATION.md)). `f1-2026` follows the 2026 rules (350 kW motor, no MGU-H, wings that open on every straight). `tests/test_simple_car_unchanged.py` locks `f1` and `f1-2025` to bit-identical outputs.
- **Six active RL algorithms and one archived.** FastTD3, FlashSAC, PPO, SAC, TQC, and an imitation-seeded Apprentice sit behind one Gymnasium API. CrossQ stays in the repository for reference but is excluded from comparison rounds after a 96% crash rate.
- **Equal-budget training and Modal cloud runs.** Every algorithm gets the same tuning time and the same wall-clock budget. `tools/cloud_train.py` launches 30 tuning jobs and 18 multi-seed final runs across 12 circuits with `Silverstone` and `Suzuka` held out.
- **16-car races and championship seasons.** Races cover qualifying, pit stops and strategy, fuel and tyre saving, yellow flags, VSC, safety cars, red flags, blue flags, penalties, and championship points. `python -m f1sim.season new --teams` gives the eight teams cars of their own, practice, set-ups and qualifying on a shared road ([docs/TEAMS.md](docs/TEAMS.md)). Pass `--aggressive` to switch rule drivers to tighter overtaking and defense.
- **Separate Ursina 3D viewer.** Includes mixed-algorithm grids (`--mixed`), live timing tower, 10 telemetry pages, chase and onboard cameras, weather controls, ERS toggles, keyboard takeover on any car, pit-stop replays, and `.f1replay` recording.

## Circuits

![Shapes of all 24 circuits coloured by elevation, with length, height difference and start line](docs/images/circuits-atlas.svg)

`Silverstone` and `Suzuka` stay strictly outside every training set so they test how drivers handle circuits they have never seen.

## Architecture

![How the simulator is built: headless core, training, and a race window that only reads what they compute](docs/images/architecture.svg)

Physics alone, on one processor core at Spielberg (`f1-2025-calibrated`, every default effect, measured 2026-12-23 on a shared cloud machine): about 127,000 car-steps per second with 64 cars and 37,000 with 16. A race with 16 rule-based drivers, contacts and race control runs at about 3,500 car-steps per second, eleven times real time. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the `Effect` contract, package boundaries, and test markers.

## First comparison

Each algorithm trained for 40 minutes of wall-clock time. Pace is lap time divided by the real pole lap, so 1.00 matches pole and lower is faster. The rule-based expert appears for reference. The table was made before the circuits, the tyres and the rule-based driver were revised in late December 2026 and has not been repeated.

| Algorithm | 14 circuits completed | 14 circuits pace | 14 circuits crash rate | Realistic car, Spielberg pace | 2 unseen circuits completed |
| --- | --- | --- | --- | --- | --- |
| FlashSAC | 14 | 1.14 | 0.1% | 1.01 | 1 |
| FastTD3 | 14 | 1.14 | 0.6% | 0.99 | 0 |
| Apprentice | 14 | 1.08 | 1.0% | 0.99 | 0 |
| PPO | 11 | 1.17 | 19% | 1.00 | 1 |
| TQC | 11 | 1.35 | 13% | 1.19 | 2 |
| SAC | 9 | 1.29 | 22% | 1.23 | 1 |
| CrossQ | 0 | n/a | 96% | 1.45 | 0 |
| *Rule-based expert* | *14* | *1.07* | *0.9%* | *1.05* | *2* |

Take these numbers with a few caveats. Each row is a single seed, so small gaps like FlashSAC versus FastTD3 sit inside run noise. Lap ratios under 1.00 on `f1-2025` mean the car model is still slightly too quick in parts, not that agents beat real drivers. Pace averages only completed circuits, which flatters PPO, TQC, and SAC. Apprentice begins from expert demonstrations rather than scratch, and each entry uses the best saved checkpoint. Wall-clock equality does not match step counts when algorithms update at different speeds, and no algorithm finishes both unseen circuits reliably yet.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
# Install core, 3D viewer, and RL libraries
uv sync --extra viewer --extra train

# Launch a 16-car mixed-algorithm aggressive race at Spielberg
uv run python -m f1sim.viewer.grand_prix --track Spielberg --mixed --aggressive --cars 16 --laps 10

# Log 20 Hz telemetry and record a binary replay
uv run python -m f1sim.viewer.grand_prix --track Spielberg --cars 16 --laps 5 --log out/spielberg_log --record out/spielberg.f1replay

# Train and evaluate a racing policy
uv run f1sim-train --algo fasttd3 --racing --upgraded --randomise --race-focus --decay --car f1-2025-calibrated --tracks Spielberg Monza Sakhir Budapest
uv run f1sim-evaluate runs/racing_fasttd3/best.zip --tracks Spielberg Silverstone Suzuka

# Run the fast headless test suite
uv run pytest -m "not slow and not viewer" -q
```

Press `Tab` to switch cars, `T` to toggle telemetry, `P` (or `1` to `0`) to flip telemetry pages, `G` to take over or release a car, `V` for weather, `E` for battery mode, `I` for the steering wheel, `O` for the track map, `Y` for the season, `N` to mute, `R` to restart, `H` for every key, and `Esc` to quit.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/README.md](docs/README.md) | Documentation hub and reading order. |
| [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | Install options, viewer modes, controls, seasons, and troubleshooting. |
| [docs/TELEMETRY.md](docs/TELEMETRY.md) | Modelled channels, placeholders, CSV/JSONL logs, `.f1replay` format, and Python API. |
| [docs/TRAINING.md](docs/TRAINING.md) | Single-car and racing environments, algorithms, flags, evaluation, and Modal cloud sweeps. |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Module boundaries, `Effect` interface, track data layers, and throughput budget. |
| [docs/FEATURES.md](docs/FEATURES.md) | Feature-by-feature realism log with `[R]`, `[M]`, `[P]`, `[F]`, and `[E]` source marks. |
| [docs/TEAMS.md](docs/TEAMS.md) | The eight teams, their weekends, and how they compare with 2025. |
| [docs/CALIBRATION.md](docs/CALIBRATION.md) | Validation of `f1-2025-calibrated` against 2023 to 2025 OpenF1 qualifying laps. |
| [docs/REALISM_PLAN.md](docs/REALISM_PLAN.md) | Original realism roadmap and acceptance rules. |
| [docs/CLOUD_RL_PLAN_2026-12-21.md](docs/CLOUD_RL_PLAN_2026-12-21.md) | Planned RL observation, reward, and generalisation upgrades. |
| [docs/CAR_PHYSICS_ROADMAP_2026-12-21.md](docs/CAR_PHYSICS_ROADMAP_2026-12-21.md) | Planned opt-in physics upgrades across every car subsystem. |
| [CHANGELOG.md](CHANGELOG.md) | Every version, newest first. |
| [docs/archive/0.1.x](docs/archive/0.1.x/README.md) | Details and pictures of 0.1.x: circuits, environment and basic car. |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Local checks, coding limits, and pull request rules. |
| [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) | Data licences, OpenF1 note, and trademark disclaimers. |

## Versions and roadmap

| Line | About | State |
| --- | --- | --- |
| 0.3.x | Drivers: rule-based drivers that race better, then reinforcement learning with all six algorithms trained again on today's car, across 12 circuits, with better observations and rewards | Rule-based drivers: `0.3.1`. Training: planned |
| 0.2.x | Simulator and car: physics, race drivers, race window | Car frozen, `0.2.23` |
| 0.1.x | Circuits, environment and basic car design | Finished, [archived](docs/archive/0.1.x/README.md) |

Every upgrade has its own number in the [changelog](CHANGELOG.md).

## Known limits

- Current racing checkpoints on disk trained on 4 circuits (`Spielberg`, `Monza`, `Sakhir`, `Budapest`). On any other circuit, `grand_prix.py` falls back to rule-based driving and appends `(rules)` to model names because unseen-track crash rates remain between 62% and 70%.
- Pit lanes follow OpenStreetMap on 22 circuits ([data/pit_lanes_osm/SOURCE.md](data/pit_lanes_osm/SOURCE.md)); their speed-limit lines and boxes are estimates, 40 to 60 m off in the median. Melbourne and Monaco have an approximate lane.
- Road widths of Monaco, and corner widths of Jeddah, Imola and Lusail, are single published or mapped figures, not measurements along the lap ([data/tracks_v2/SOURCE.md](data/tracks_v2/SOURCE.md)).
- Real F1 steering angles are not published, so steering is checked indirectly through path and corner speed.
- On `f1-2025-calibrated`, ideal laps are 1.5% faster than real qualifying laps on average (0.1% slower at Monza to 3.4% faster at Zandvoort), and slow corners are 7% too fast. `python -m f1sim.realism` shows every error, [docs/KNOWN_LIMITS.md](docs/KNOWN_LIMITS.md) the important ones. Parts of it need data that is not in this repository, and say so.

## Licences and notices

**Copyright © 2026 [AkCodes23](https://github.com/AkCodes23).** This covers the simulator's code, documentation, pictures and films. It does not cover third-party material: circuit and map data, OpenF1-derived values, the FlashSAC code, and the names and emblems of teams and of Formula 1. To credit this work, use [CITATION.cff](CITATION.cff).

**No commercial use.** The simulator is free to use, change and share for non-commercial purposes under the [PolyForm Noncommercial License 1.0.0](LICENSE). Any commercial use needs written permission from [AkCodes23](https://github.com/AkCodes23). Versions up to commit `da063a3` (23 December 2026), release `v0.2.0` included, were under the MIT License. Circuit data, OpenStreetMap run-off and pit-lane data, and third-party code keep their own terms, listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

This is an unofficial project whose source is public. It is not affiliated with Formula 1, the FIA, or any team. F1 and Formula 1 are trademarks of Formula One Licensing B.V. `LIVERIES` defines 11 original invented teams. Optional real team names in `TEAMS` and local emblems in `data/local/logos/` are kept for personal, non-commercial use.
