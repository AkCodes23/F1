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
Not simulated, so not shown: single brake discs.

Saving (2026-12-19, `race/saving.py`), one car, 3 laps of Spielberg at pace 0.97: full fuel saving burns 10% less for
about 1.5 s a lap, full tyre saving wears about 5% less for about 1.2 s a lap. The test asks for 3% less wear: the size of
the effect is an estimate [E], so the test checks its direction with a margin, not the exact 5%.

Cold tyres and fuel weight (2026-12-19, `RaceDrivers._feel`): race drivers judge tyre grip and the weight of the fuel with
or without a `Sky`. Before, a car at pace 0.98 or more slid up to 86 degrees on lap 1; now 3. Cost: at pace 1.00 steady laps
are about 1.4 s slower. That is the real cost of cold front tyres and fuel, not of the judgement: the front axle limits the car
(51 against 57 m/s^2 for the rear at 65 m/s), and judging each axle by itself would give 0.0002 more grip. With every
effect on, all 22 cars finished 6 laps at seeds 0, 1 and 2; with 110 kg and no effects there were still 217 contacts.

Wheels, pressure, engine temperature (2026-12-20): `sim/wheels.py`, `sim/pressure.py`, `sim/cooling.py`; `sim/full.py` lists
every effect in the right order. Wheels alone, one car with the expert: at most 0.08 s a lap slower on eight circuits. The front left
wears most at Barcelona (11.1% against 6.6%) and Silverstone (9.5% against 6.9%). In races the engine stays at 106 to 112 C, well
below its limit of 130 C, so heat protection has not yet mattered in a normal race.

Rain (2026-12-20): `Sky.ahead` forecasts the water on the road, with what the cars push away, for start tyres and stops. That alone did
not keep cars on the road: they spun because a driver aimed at a new line at once with the rear tyres at their limit.
`race/easing.py` moves over smoothly, with less throttle meanwhile. Cars lost, of 22 a race, 6 laps: before, 17 in 6 rain races;
after, on seeds not used to choose the settings and with every effect on, 4 in 9 rain races and 0 in 6 dry ones.
Cars touch 3 to 8 times a race (28 times in 5 races, 22 of them on lap 1, one with a sliding car). `Race.hits` counts control
steps in contact, up to 318 a race, not collisions.
The smooth change of line is always on for `RaceDrivers`, so dry races differ from those before 2026-12-20 on purpose. The expert
alone, trained drivers and their training are unchanged. In the pit lane the engine and the tyres' gas keep their state.

Damage (2026-12-20): `sim/damage.py`, and `race/trouble.py` for what driver and pit wall make of it. Contact breaks noses and floors,
kerbs wear out the suspension, tyres go flat, and engine, gearbox, brakes or hydraulics fail (1 car in 25 over a race distance [E]).
A flat tyre or broken nose brings a car in at once. Drivers spare a damaged car and go round a wreck, and a car that has broken down
coasts to the side. Without those rules one wreck stopped the field and 17 of 22 cars went out, because waiting in the
queue counted as being stuck. Now 6 of 132 cars went out in 6 races of 6 to 8 laps (Monza, Spielberg, Silverstone, one in rain).
The queue rule and the way round a wreck hold without Damage too, so races with a wreck differ from those before that date.

The corrected car (2026-12-20): `"f1-2025-calibrated"`, see CALIBRATION.md. `"f1-2025"` drives bit-identically to before; trained
drivers belong to it.

## Races with the trained models (2026-12-20)

`python -m f1sim.viewer.grand_prix [--drive] [--cars 22] [--laps 10] [--car f1-2025-calibrated]`

- **Field** (`viewer/field.py`): the best model of each algorithm in `runs/realistic_car_*`, and one car of rules. On a circuit where a
  model never trained, the rules drive its car and its name says so.
- **Helper** (`race/models.py`): the models learned alone, without other cars, pits, wear or weather. The rules take the wheel in traffic, near
  the pits and when a car goes astray, and give it back on a straight. Share of helped time in one 5-lap race: 18 to 53% on
  `f1-2025`, 20 to 39% on `f1-2025-calibrated`. PPO and Apprentice still go off; that needs training, not more help.
- **Player** (`--drive`): last on the grid, on the corrected car, put back on the road after going off, stops only when asked (B).
- **Race control** (`race/control.py`, `race/penalties.py`): yellow flags, virtual and full safety car, restart, blue flags, penalties. The race of
  models runs with yellow flags only (`neutralise=False`), because behind a safety car the rules drive and there is nothing to compare.
- **Racing line**: drivers of this window use the line of least lap time (`fast=True`); everywhere else the old line stays the default.

Open: pit loss under a safety car is not cheaper for the strategist; drivers do not yield to blue flags; floor damage is never mended;
a damaged car is called in only 200 to 500 m before the pit entry; two wrecks within 9 m on both sides of the road block it (2 of 168
arrangements tried); on the fast line two cars touched at Spa while side by side (1 of 9 dry races); pit lanes are not the real ones.
