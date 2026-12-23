# Architecture

F1 RL Sim separates fast headless simulation from rendering. You can run millions of physics steps, full seasons, and multi-car evaluations on a server with no display or PyTorch viewer dependencies installed.

![System architecture diagram showing headless core, RL training layer, strict one-way boundary, and separate Ursina 3D viewer](images/architecture.png)

## One-way dependency rule

Code inside `car/`, `track/`, `sim/`, `race/`, and `rl/` must never import `f1sim.viewer`. The viewer reads state and telemetry from the simulation and passes player inputs back when a user takes control of a car. Tests enforce the split indirectly by running the entire headless suite without Panda3D or Ursina open.

## Package overview

| Package | Responsibility | Key files |
| --- | --- | --- |
| `src/f1sim/track/` | Circuit geometry, elevation, banking, DRS zones, run-off bands, bumps, and racing-line solvers. | `catalog.py`, `catalog_v2.py`, `road.py`, `fast_line.py`, `bumps.py`, `mesh.py` |
| `src/f1sim/car/` | Physical car specifications, compounds, thermal and wear condition kernel, setups, and circuit wing levels. | `params.py`, `dynamic.py`, `race_car.py`, `compounds.py`, `condition_kernel.py`, `wings.py` |
| `src/f1sim/sim/` | Vectorised Numba physics step, composable effects, weather, ride height, power unit, cooling, damage, telemetry, and rule-based expert. | `batch.py`, `dynamics.py`, `effects.py`, `full.py`, `telemetry.py`, `expert.py` |
| `src/f1sim/race/` | Multi-car race simulation, contact physics, wake and slipstream, overtaking, pit stops, strategy, flags, safety car, weekends, seasons, and model drivers. | `race.py`, `full_race.py`, `drivers.py`, `overtaking.py`, `pitstops.py`, `control.py`, `red_flag.py`, `field.py`, `roster.py` |
| `src/f1sim/rl/` | Gymnasium and SB3 environments, six active algorithms plus archived CrossQ, training budgets, evaluation, tuning, and comparison. | `env.py`, `racing.py`, `stages.py`, `train.py`, `evaluate.py`, `tune.py`, `compare.py`, `upgrades.py` |
| `src/f1sim/viewer/` | Ursina 3D rendering, cameras, timing tower, 10-page pit-wall telemetry, replay recording, and live training dashboard. | `grand_prix.py`, `race.py`, `app.py`, `pitwall.py`, `pages.py`, `replay.py`, `scenery.py` |

## Physics step and composable effects

`BatchSim` advances all cars simultaneously inside Numba-compiled array kernels (`src/f1sim/sim/dynamics.py`). Every optional realism subsystem implements the `Effect` interface in `src/f1sim/sim/effects.py`:

```python
class Effect:
    def bind(self, sim) -> None: ...
    def renew(self, sim, c: int) -> None: ...
    def before(self, sim, cond: np.ndarray, actions: np.ndarray) -> None: ...
    def after(self, sim, actions: np.ndarray, active: np.ndarray) -> None: ...
    def channels(self) -> tuple: ...
```

On each control step (`dt = 0.05 s`, 20 Hz), `BatchSim` copies the per-car condition matrix `cond` and calls each effect's `before()` method in order. Effects multiply factors or add offsets to mass, slope, bank, and heave rather than overwriting each other. After the physics step updates `sim.force`, each effect's `after()` method advances its internal state arrays (temperatures, wear, battery charge, water depth, damage).

Telemetry stays opt-in. An effect declares its channels in `channels()`, and `Telemetry` reads them only when a session or logger asks for recording. During RL training, no `Telemetry` instance exists, so recording adds zero overhead.

## Car models and immutability

- `f1` is the simple point-mass car used for early experiments.
- `f1-2025` is the original dynamic car with fitted parameters.
- `f1-2025-calibrated` adds circuit wing levels and calibrated braking, power, drag, and tyre grip.

`tests/test_simple_car_unchanged.py` locks `f1` and `f1-2025` to bit-identical outputs so old benchmarks remain valid. All new realism work goes on `f1-2025-calibrated` behind default-off flags, documented with source marks in [FEATURES.md](FEATURES.md).

## Track data layers

`catalog_v2.py` exposes 23 active circuits in `CIRCUITS` and holds `LasVegas` in `WAITING` until better width data is available. Each circuit combines:

- Centreline coordinates, widths, elevation, and banking from `data/tracks_v2/<circuit>.csv`.
- OpenStreetMap-derived run-off surfaces and barrier distances from `data/runoff/<circuit>.csv` and `circuits.json`.
- Wave-based roughness from `src/f1sim/track/bumps.py`.
- Derived 3D geometry (rubbered-in racing groove, 16-car starting grid U-brackets, DRS lines, and 150, 100, and 50 m brake boards) generated on load by `src/f1sim/track/mesh.py`.

## Performance floor

Throughput on 64 cars at Spielberg (`f1-2025-calibrated`, 50 warmup steps, 3 runs of 400 steps):

- Default effects: **138,050.6 car-steps/s**
- With `split_yaw=True` and `dirty_air_heating=True`: **139,595.2 car-steps/s**

On one processor core (2026-12-23, shared cloud machine, processor time, `all_effects(corrected=True)`): 127,000 with 64 cars, 37,400 with 16,
37,900 with 16 and every opt-in effect. A race of 16 rule-based drivers with contacts, pits and race control: about 3,500; two thirds of that time
are the drivers.

Any new physics effect must keep the full car at or above 25,000 car-steps/s and within 25% of the default baseline.

## Test markers

`pyproject.toml` defines three pytest markers:

- `slow` marks long-running convergence and all-circuit checks.
- `viewer` marks tests that require Ursina or window rendering.
- `rl` marks tests that train or converge RL policies.

For day-to-day verification, run `uv run pytest -m "not slow and not viewer" -q`.
