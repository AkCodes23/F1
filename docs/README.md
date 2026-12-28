# Documentation

Everything here describes the current Python simulator and Ursina 3D viewer. Start with the page that matches what you want to do.

## Reading order

| Guide | What it covers |
| --- | --- |
| [GETTING_STARTED.md](GETTING_STARTED.md) | Installation, running circuits, driving yourself, launching 16-car races, keyboard controls, and troubleshooting. |
| [TELEMETRY.md](TELEMETRY.md) | Live 10-page pit-wall telemetry, all 166 modelled channels and 9 placeholder channels, CSV and JSONL disk logs, `.f1replay` binary layout, and OpenF1 comparison scripts. |
| [TRAINING.md](TRAINING.md) | Single-car and multi-car racing Gymnasium environments, all six active RL algorithms, fair wall-clock budgets, evaluation, and Modal cloud runs. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Package layout, the one-way boundary between headless simulation and the viewer, the `Effect` lifecycle, car immutability, and test markers. |

## Technical references and plans

| Document | What it covers |
| --- | --- |
| [FEATURES.md](FEATURES.md) | Detailed log of every realism feature, opt-in flag, and source mark (`[R]` real, `[M]` measured, `[P]` physics, `[F]` fitted, `[E]` estimate). |
| [CALIBRATION.md](CALIBRATION.md) | How `f1-2025-calibrated` was checked and adjusted against 2023 to 2025 OpenF1 qualifying laps, including error tables and open weaknesses. |
| [KNOWN_LIMITS.md](KNOWN_LIMITS.md) | Where the frozen car, its circuits and its races still differ from real ones. |
| [REALISM_PLAN.md](REALISM_PLAN.md) | Original realism roadmap, acceptance rules, and subsystem ordering. |
| [CLOUD_RL_PLAN_2026-12-21.md](CLOUD_RL_PLAN_2026-12-21.md) | Planned improvements for RL observations, rewards, unseen-circuit generalisation, and cloud GPU runs. |
| [CAR_PHYSICS_ROADMAP_2026-12-21.md](CAR_PHYSICS_ROADMAP_2026-12-21.md) | Planned opt-in physics upgrades for aero, engine, brakes, tyres, chassis, suspension, transmission, and ERS. |
| [BUG_HUNT_2026-12-20.md](BUG_HUNT_2026-12-20.md) | Full-distance race audit documenting collision, neutralisation, blue-flag, fuel, tyre, and warning bugs. |

## Repository notices

- [CONTRIBUTING.md](../CONTRIBUTING.md) explains local checks, coding limits, and pull request rules.
- [CHANGELOG.md](../CHANGELOG.md) lists every version, newest first.
- [archive/0.1.x](archive/0.1.x/README.md) keeps the details and pictures of 0.1.x.
- [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md) lists licences and attributions for track data, OpenStreetMap run-off, OpenF1-derived values, and trademarks.
