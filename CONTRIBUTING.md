# Contributing

Install Python 3.12 and [uv](https://docs.astral.sh/uv/), then install the core, viewer, and RL extras.

```bash
uv sync --extra viewer --extra train
```

## Checks before opening a pull request

Run the fast test suite and linter locally.

```bash
uv run pytest -m "not slow and not viewer" -q
uv run ruff check src tests
```

Run slow convergence tests or off-screen viewer checks when your change affects RL training or rendering.

```bash
uv run pytest -m slow -q
uv run pytest -m viewer -q
```

## Project rules

- Keep the core headless. Code in `car/`, `track/`, `sim/`, `race/`, and `rl/` must not import `f1sim.viewer`.
- Keep the `f1` and `f1-2025` car models bit-identical. `tests/test_simple_car_unchanged.py` enforces this check. Put realism changes on `f1-2025-calibrated`.
- Put new physics features behind an option that defaults to off, and document each feature with its source mark in [docs/FEATURES.md](docs/FEATURES.md).
- Keep `Silverstone` and `Suzuka` out of training rounds so they stay valid held-out test circuits.
- Write a failing test first, then add the fix. Keep files under about 400 lines and functions under 50 lines.
- Give every upgrade a version number of its own at the top of [CHANGELOG.md](CHANGELOG.md): 0.2.x for the simulator and the car, 0.3.x for reinforcement learning.
- Do not commit raw OpenF1 telemetry (`data/reference/`), generated caches (`data/cache/`), training outputs (`runs/`), or local renders (`out/`).

## Licence of contributions

The project is under the [PolyForm Noncommercial License 1.0.0](LICENSE), and AkCodes23 may also license it to others on other terms, commercial ones included. By opening a pull request you confirm that the work is yours, and you allow AkCodes23 to use and license it in both ways.
