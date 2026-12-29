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
| Presentation | Ursina 3D viewer, cameras, timing tower, replays, liveries | `viewer/grand_prix.py`, `viewer/race.py`, `viewer/liveries.py`, `viewer/replay.py`, `viewer/capture.py`, `tests/test_replay.py`, `tests/test_liveries.py` |

## Accepted when
Filled in per group with its checks. Validation runs one group at a time, once no training is running.

Decided 2026-12-19: porpoising is optional and off by default; telemetry checks use OpenF1, because FastF1's data
needs an F1 TV account; steering angles are not published, so steering is only ever estimated. The full car with
every effect must reach 25,000 car-steps per second; each effect is timed on its own.

Joined so far (2026-12-19): all effects together (`tests/test_effects_together.py`), wet grip fitted to the published
crossovers and shared with the strategy (`tests/test_wet_crossovers.py`), pit stops (`race/pitstops.py`), grid order,
laps at the flag and fastest lap in `Race`, drivers that judge a wet road, and `--record` in the viewers.
Open: speed of each effect, gusts of 4 m/s throw the simple test driver off, 3 of 8 expert cars retired in a rain race,
pit-lane starts, pit stops in the replay picture, set-up names of parc ferme.

Telemetry (2026-12-19): an effect lists its channels in `channels()`, a race in `race/telemetry.py`; `viewer/pages.py`
says what each page of the panel shows and hides what is not computed. Every effect at once, with all pages:
`python -m f1sim.viewer.grand_prix --track Spielberg --cars 22 --laps 10` (also `--rain`, `--wind`).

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
Since 0.2.20 the corrected cars judge contact by `sim/crash.py`: the part that was touched breaks, with the energy it has to absorb, small damage
costs little, and a car stops for a new wing only if the laps left pay for it. The older cars keep the first rule.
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
arrangements tried); on the fast line two cars touched at Spa while side by side (1 of 9 dry races); pit lanes are the real ones (data/pit_lanes, else data/pit_lanes_osm), Yas Marina's without its tunnel.

## The corrected car in a race (2026-12-20)

`race_car("f1-2025-calibrated", circuit)` in `car/race_car.py` builds it, `all_effects(..., corrected=True)` adds its
effects, and the race window uses both with `--drive` and `--cars`. `"f1"` and `"f1-2025"` are unchanged to the last bit.

| Part | Where | What it rests on |
|---|---|---|
| Wings per circuit | `car/wings.py` | [M] drag on the straights of 16 real laps. Cornering was not used, and agrees at Monza and Budapest |
| Engine and motor in races | `sim/wearing.py`, `matched_engine` | [E] 596 kW engine, [F] 54 kW MGU-H, [R] that the MGU-H may feed the motor directly; see "Power unit" in CALIBRATION.md |
| Gear ratios | `MEASURED_GEARS` | [M] 16 real laps. 1st gear rests on 10 samples |
| Air at the circuit's altitude | `track/facts.py`, `sim/weather.py` | [R] altitudes, with their errors; [P] density |
| Engine braking | `sim/drivetrain.py` | [E] 75 kW at 11,000 rpm. The real laps have about 30 moments of coasting, too few to fit |
| Gear-change time | `sim/drivetrain.py` | [R] 3 ms; worth hundredths of a second a lap |
| Lock-up and wheelspin | `sim/drivetrain.py`, `slide_loss` | [E] off: every driver here, and a keyboard, brakes with a full pedal and would always lock |
| Downforce lost in a slide | `sim/airflow.py` | [E] |
| Travel time of the DRS flap | `sim/airflow.py` | [E] |

Tried and not used: electric power that fades along a straight. One lap per circuit cannot tell it from drag: adding it
to the fit changed the error by less than 0.5%. `PowerUnit` still has its deployment plan.

Left out on purpose: a differential, wheels with a speed of their own, and tyre relaxation. There is no public figure to
check them against.

Ideal laps on the same line against 16 real laps, one car everywhere against the wings of each circuit:

| | one car | wings per circuit |
|---|---|---|
| Top speed, mean error | 5.9 km/h | 3.5 km/h (Monza 332 against 348 km/h before, 348 now) |
| Lap time, mean error | 2.1% | 2.2% |

So the wings repair the straights and not the lap. What is left is cornering: Singapore, Sakhir, Baku, Monaco and Jeddah
come out 3 to 5.5% too fast, Spielberg and Monza 2 to 2.6% too slow.

Grip of the road per circuit was tested as the reason and rejected. It would move all corners of a circuit alike, but the
slowest speed in a corner, ours over the real one (median), reads:

| | slow corners | medium | fast |
|---|---|---|---|
| Sakhir | 1.23 | 1.02 | 0.97 |
| Baku | 1.19 | 1.04 | |
| Singapore | 1.12 | 1.18 | 1.03 |
| Jeddah | 1.09 | 1.11 | 0.92 |
| Budapest | 1.01 | 1.01 | 0.95 |
| Spielberg | 0.89 | 0.87 | 0.89 |

These are medians of one to seven corners. A grip factor would hide the fault: the shape and width of slow corners, or how
they are driven. Only Spielberg looks alike everywhere, and its drawing is known to be poor. Better road data comes first.

The rule-based driver in the winged car, alone, from fresh tyres and at its highest grip level (0.98), stays on the road at
all 16 circuits. Its lap against the real one is +2.3% on average, from -2.2% (Singapore) to +5.2% (Spa, Spielberg). At the
0.88 level of a careful race pace it is +5.7%.

Seven more circuits can be raced since 2026-12-20, and Las Vegas waits (`catalog_v2.WAITING`). The figures above are for the first 16.
One lap of the rule-based driver at 0.98 and the ideal lap, against the real lap, with wings, in standard air:

| | driver | ideal | drag area [M] | tyres [R] | pressures at the start |
|---|---|---|---|---|---|
| Shanghai | +4.0% | -1.7% | 1.39 | C4 C3 C2 | [R] |
| MexicoCity | +1.0% | -5.3% | 1.14 | C5 C4 C2 | [E] of Spielberg |
| SaoPaulo | +1.1% | -4.7% | 1.27 | C4 C3 C2 | forum post, not checked |
| Imola | +4.5% | -2.9% | 1.42 | C6 C5 C4 | [E] of Montreal |
| Lusail | +4.4% | -1.7% | 1.43 | C3 C2 C1 | [R] |
| Miami | +1.2% | -3.5% | 1.25 | C5 C4 C3 | [E] of Jeddah |
| Zandvoort | +5.1% | -2.2% | 1.46 | C4 C3 C2 | [E] of Suzuka |
| Las Vegas, waiting | -3.1% | -7.4% | 1.08 | C5 C4 C3 | forum post, not checked |

Asphalt classes are read from Pirelli's wording [E], and none of the eight has a measured tyre factor. Not simulated: the limit of
25 laps per set of tyres in Lusail in 2025. No width of the road was found for Las Vegas; 13 m is a guess.
Known faults with the rule-based driver: "f1-2025" spins at 2740 m in Sao Paulo on its second lap, and "f1-2025-calibrated" without
wings at 2200 m in Lusail. With the wings of the races it laps all seven cleanly, four laps each. In short starts of 8 cars, 3 each,
cars touched in two of three in Imola (near 1000 m) and one of three in Zandvoort (near 620 m); nowhere else.

Planning with more than the car's grip was tried on six circuits: 1.02 gains 0.2 to 0.9 s a lap on five and loses 1 s at
Spa; from 1.07 the car leaves the road on most. So asking more of this driver yields at most about 1%, and 0.98 stays. At
Spielberg, Monza and Spa even the ideal lap is 1.4 to 2.6% slower than the real one, which no driver can win back: that part
belongs to the circuits (or the wings and grip there).

## What lies beside the road (2026-12-20)

`track/runoff.py` knows, every 5 m and on both sides, the ground beyond the white line (asphalt, gravel, grass, up to five
bands) and the distance to the barrier. `sim/runoff.py` lets every wheel of the corrected car feel it; `"f1"` and `"f1-2025"`
keep their grass everywhere. Data and what it is worth: `data/runoff/SOURCE.md`. OpenStreetMap, ODbL, credit needed.

| Ground | Friction of a tyre, dry | wet | Rolling resistance |
|---|---|---|---|
| asphalt | 0.95 of the road's [E] | the road's film (`sim/weather.py`) | none more |
| gravel | 0.56 [R, road cars] | 0.61 [R] | 0.21 of the weight at speed, 0.41 once sunk in [F to 11 coasting tests]; change at 2.5 m/s [E] |
| grass | 0.37 [R, road cars] | 0.225 [R] | 0.05 [E] |

Friction on loose ground is the ground's, not a share of the car's grip, so grass leaves this car about 0.20 of its grip (0.17 before its friction was lowered on 2026-12-23) where
it had 0.50. Barriers are mapped for 46 to 87% of the places at Austin, Spielberg, Spa, Sakhir, Montreal, Suzuka and
Silverstone, 4 to 22% at Monza, Budapest, Yas Marina, Catalunya and Monaco, and nowhere at Melbourne, Singapore, Jeddah, Baku,
Miami and Shanghai. Published barriers (`data/runoff/walls.json`) go over the map: some at Singapore, Montreal, Jeddah, Melbourne and
Shanghai (1 to 17% of the places); none were found for Miami. Unmapped barriers stand in front of mapped grandstands. Gravel is mapped at Monza, Silverstone and Suzuka. The rest is an estimate.

`into_barriers(sim, far_off)` stops cars at the barrier and says which are out: those that meet it at more than 14 m/s [E].
Without surroundings it is the old rule, out beyond 12 m. A race uses it only once `race/race.py` calls it.

**Gravel traps.** A car that all but stops sinks in, and its wheels spin: from below about 3 m/s it stays, from 3 m/s on full throttle
gets it out. The race then retires it and shows yellow by its usual rules. Check, not used for the numbers [R]: 190 to 107 km/h with
locked wheels gives 1.12 g, FIA's report on Silverstone 1999 says 1.1 g. 128 cars sent into gravel at 5 to 60 m/s (four circuits): 41 stuck,
8 before.

**Kerbs** (`data/runoff/kerbs.json`, `track/kerbs.py`, `track/kerb_mesh.py`): inside at the apex, outside at the exit, in FIA's profiles
(negative 25 and 50 mm, Vallelunga, bevelled 50 mm, combination 120 mm [R]). Physics and picture read this one file. Which circuit
has which kerb where is published for few corners; every entry has its mark. Wet paint loses another 17.5% [R: 15 to 20%]. Rule
drivers still look at the old kerbs (`road.kerb`) when they plan.

Left out: cars rolling over, stones on the road, tyre barriers that give way.

A barrier pushes back where the car touches it, so a car that slides in at an angle is turned along it and can drive on. A car
standing with its nose against a barrier stays there until the race retires it: the drivers have no reverse gear.

## How a race is driven: flags, starts, form, orders, radio (2026-12-20)

`race/realism.py` says what a race has (`Race.realism`). All of it is off for `"f1"` and `"f1-2025"`. `full_race` turns it on for
`"f1-2025-calibrated"`; team orders only in seasons. `race/conduct.py` (`RacingDrivers`, the base of `ModelDrivers`) joins the parts.

| Part | File | What it does | Where the numbers come from |
|---|---|---|---|
| Blue flags | `giving_way.py` | a lapped car leaves the line on a straight and eases off there, down to 70% of its planned speed | 1.2 s and 5 s [R]; three posts [E], no FIA paper read gives a number |
| Starts | `starts.py` | five lights, reaction, clutch; time 0 is lights out, so `race.t` starts below zero | lights, reaction, 0 to 100 km/h [R]; failed starts 5% [E] |
| Slow stops | `slow_stops.py` | standing time drawn from 529 real stops below 7 s | [M] OpenF1; median 2.6 s |
| Red flag | `red_flag.py` | back to the grid in order, new tyres, one lap back for lapped cars, standing start | procedure [R] 2025 Sporting Regulations 57 and 58; what triggers it, speeds and the 10 s wait [E] |
| Form | `form.py` | laps differ, small mistakes, fatigue; not for trained models | lap spread aims at [M] 0.25%, not checked against it; the rest [E] |
| Team orders | `team_orders.py` | no fights between cars c and c + 11, the slower one lets the faster one by | all [E] |
| Radio | `radio.py` | one short line at a time for the car you follow | from the state of the race |

Measured with 22 cars, three starts each: after 6 s the metres gained differ by 11 to 12 m (standard deviation) instead of about 1 m.
Contacts on lap 1 rose from 0, 3 and 1 to 0, 4 and 7 at Monza, Sakhir and Spielberg, with 2 cars out at Spielberg.

## Wear, weather and bumps of each circuit (2026-12-20)

All of it belongs to the corrected car; `"f1"` and `"f1-2025"` are unchanged to the last bit. In `all_effects(corrected=True)`: the first
three. Only in `full_race` without a `weather`: the fourth. Only in a season made with `--parts`: the last. Steady laps of one car
alone at Austin, Monza and Suzuka, seconds slower [M]:

| Part | Where | Lap | What it rests on |
|---|---|---|---|
| Bumps | `track/bumps.py`, `sim/road_bumps.py`, `Ride(bumps=)` | -0.01 to 0.00 | [R] which circuits are bumpy, [E] every size (0.5 to 1.6 mm rms) |
| Turbo response | `sim/turbo.py` | -0.02 to +0.02; without an MGU-H 0.14 to 0.26 | [R] that the MGU-H hides it, [E] all numbers |
| Flat spots | `sim/flat_spots.py` | -0.03 to +0.02 with the worst spot on one front tyre | [E] sizes; [M] normal braking stays clear of the limit |
| Usual weather, road that follows the sun | `track/climate.py`, `sim/climate.py` | -0.1 (Monza), +0.3 (Suzuka) | [R] FIA reports of one or two races, [M] wind from OpenF1 |
| Parts of the power unit | `race/components.py`, `sim/engine_age.py` | 0.35 to 0.41 at the end of an engine's life | [R] limits and penalties of 2025, [E] lives, wear, 2% power |

Flat spots: in 20 races of 12 cars and 4 laps, 4 cars in 2 races got them, always in an accident at Monza; in the rest a full pedal
made none. Cars out in 8 pairs of races (Austin, Monza, 96 cars): 2 without the first three, 4 with them, 2 with the weather as well; these
few cannot tell the effect from luck. Three effects together cost 0 to 3% of the step time, within the noise of the clock.

Open: the plain `ExpertDriver` alone left the road at Austin in the circuit's weather (46 C road); race drivers, who feel their tyres,
did not in 4 races. The modelled road cools by 1.3 to 3.6 C in a race where Imola and Baku lost 6 to 8. Bumps are higher
at the places published for Austin, Singapore, Baku, Interlagos and Monaco (`data/runoff/bumps.json`, heights [E]) and the rest of the
lap is smoother, so the lap's rms stays; elsewhere they are even. No gearbox penalties: the rule was taken out for 2025.

## Team looks and surroundings in the race window (2026-12-20)
Pictures only: no physics, no reward and no driver depends on them. `viewer/decals.py` puts emblem, number and team name
on the cars, one textured mesh per car, all from one picture that `viewer/decal_sheet.py` draws. `viewer/pit_teams.py`
gives every garage its team's colours and a sign; boxes without a team stay grey. Teams carry no algorithm: a car is
still named by the model that drives it.

`viewer/emblems.py` takes a picture from `data/local/logos/<CODE>.webp` or `.png` (an SVG must be converted first) and
tints it if it has one tone; without a file it draws an emblem of its own. Logos are for this laptop only. Never in a
public copy: `data/local/`, and `TEAMS` in `viewer/liveries.py` with its test `tests/test_teams.py`.

`viewer/runoff_ground.py` draws the gravel and asphalt of `data/runoff` (OpenStreetMap, ODbL, credit needed). The drawn
barriers keep their own distance (17 m, 3.5 m in streets), not that of the data, so wider run-off is cut off there.
`viewer/landmarks.py` adds dunes, knolls and a stadium [E]: invented, not the shape or place of a real one.
Switches per circuit: `runoff`, `mounds`, `arena` in `viewer/themes.py`.

Braking zones (2026-12-20, `race/braking.py`, calibrated car only; to be merged after the training round): following by time
told a car that was a little late to go up to 1.2 times the leader's speed there, right into the braking zone, and the check
that followed asked for more braking than the car has (111 m/s^2 against about 30 at Spielberg's Turn 3). Now a car behind
keeps the speed from which 85% of its own brakes, less the downforce lost in the leader's air, stop it behind a leader that
brakes as hard as it can to the corner's speed. Full races (viewer set-up, 16 cars, 5 laps, seeds 10 to 29, not used for
anything else) at Spielberg, Mexico City, Imola and Silverstone: contacts 413 against 250, in braking zones 212 against 113,
control steps in contact 6570 against 3946, cars out 107 against 82, passes 3460 against 3350; fewer contacts in 49 races,
more in 22. `"f1-2025"` is not affected.
Open: a spin on lap 1 at Imola near 1150 m (the edge rule in `RaceDrivers._keep_on_road` moves the target 1.3 m in 0.2 s
after a change of path) and a weave at Spielberg 2600 to 2800 m from lap 2 on, also with one car alone (the expert's
steering swings with the rear slip between 2 and 10 degrees).

Close racing (2026-12-29, 0.3.0, `race/drivers.py`, `path_choice.py`, `braking.py`, `battery.py`, `foresight.py`; corrected car and `f1-2026`): the driver behind counts
on the car ahead going on with `DRIVES_ON` 0.6 of the corner speed [E], unless that one is in a queue, less `UNSURE` 2.5% of the braking distance [E]. Within `SEEN_M` 30 m
he uses the distance between the cars, not the metres of the centreline. The battery is held at `FILLED` while chasing and spent on the run (`RUN_S` 2.5 s of straight [E]).
`Foresight` keeps, per car and braking point, what share of the grip a corner cost beyond `USUAL` 4% [E]; new tyres clear it. 20 full races: CHANGELOG, 0.3.0.

## Realism upgrades and RL tooling (2026-12-21)

New physics features are off by default so `f1`, `f1-2025`, and existing `all_effects(corrected=True)` runs stay bit-identical
unless opted in.

| Part | Where | What it does | Basis |
|---|---|---|---|
| Split-mu yaw torque | `sim/wheels.py` (`WheelParams.split_yaw=False`), `sim/full.py` (`all_effects(..., split_yaw=True)`) | Adds `0.5 * track_width * Fx * (g_r - g_l) / (g_l + g_r)` into `COND["yaw_push"]` under braking or throttle across unequal left/right grip | [P] |
| Dirty-air radiator intake heating | `sim/cooling.py` (`CoolingParams.dirty_air_temp=0.0`), `sim/full.py` (`all_effects(..., dirty_air_heating=True)`) | Adds a 35 C full-wake intake air temperature rise scaled by slipstream drag drop in `protect_engine`/`heat_engine` | [E] |
| SC/VSC pit-loss bypass discount | `race/pitstops.py` (`PitStops.neutral_share`), `race/control.py` (`RaceControl._instruct`) | Discounts current `Situation.pit_loss` by `road_time * (1 / max(share, 0.2) - 1)` when `share < 1.0`; `pit_loss_later` stays unchanged | [P] |
| Red-flag tyre-set guard | `race/red_flag.py` (`_service`) | Restricts free red-flag tyre swaps to compounds remaining in `race.pits.boxes.can_fit(c)` and prevents negative set counts | [R] |
| Local air-density qualifying | `race/sessions.py` (`RealSimulator.qualify`, `_alone`) | Uses `Sky(replace(Weather(), altitude=FACTS[track].altitude_m))` for `f1-2025-calibrated` and scales planning aero by `density / AIR_DENSITY` | [R] altitude, [P] density |
| RL evaluation and training tooling | `rl/evaluate.py`, `rl/train.py`, `rl/compare.py`, `rl/env.py`, `rl/racing.py`, `rl/tune.py` | Race-aware `evaluate.py` (`RaceExam`), `Budget.step_marks=(100_000, 250_000, 500_000)`, equal-steps comparison flagging step-0-only runs, opt-in `--randomise` (off by default; grip ±10%, drag ±5%), `racing_many` 12-circuit benchmark and `--seeds` sweep | [E] randomisation ranges |

Measured throughput (64 cars at Spielberg, `race_car("f1-2025-calibrated", "Spielberg")`, `wearing=True`, 50 warmup steps,
3 runs of 400 steps): trunk baseline `[130626.2, 139687.3, 128579.9]` median `130,626.2` car-steps/s; with
`all_effects(corrected=True, split_yaw=True, dirty_air_heating=True)` `[120156.5, 127253.2, 130257.3]` median `127,253.2`
car-steps/s (-2.6%, above the 25,000 floor and within the 25% limit).

## Integration fixes and 3D viewer update (2026-12-21)

The unified codebase combines PR #8 (`FRONT_SHIFT = 0.29`, `0.31 kg/km` fuel, `mguh_direct_power`), PR #10 (opt-in `split_yaw`, `dirty_air_heating`, SC/VSC pit-loss discount, red-flag tyre guard, altitude air-density qualifying, RL evaluation and tuning tools), 16-car defaults, the `PIT_SIDE_M` pit-entry fix, and the Ursina-only 3D viewer.

| Fix | Where | What changed | Basis |
| --- | --- | --- | --- |
| Blue-flag false penalties | `race/giving_way.py` (`path`) | Uncalm rule drivers return `usual` without setting `_could` or `side`. Only cars with a real yielding opportunity can receive penalties. | [R] |
| Lapped-car cut-across | `race/giving_way.py` (`_clear_side`) | Excludes the lapping car's physical lateral side (`SIDE_M = 0.5` m) alongside `expert.path[whom]`. | [E] |
| Red-flag damage pit-call spam | `race/pitstops.py` (`closed`), `race/red_flag.py` | Closes `PitStops.before_step()` during `RED` and reopens on green or restart so damaged cars are not re-logged every step. | [R] |
| `wet_grip` warnings | `sim/weather.py` (`grip_in_water`) | Removed nested division by speed (`over = max(depth * s * s / (CLEARS_MM[tread] * FLOAT_SPEED * FLOAT_SPEED) - 1, 0.0)`). Produces zero Numba RuntimeWarnings. | [P] |
| Linux checkpoint loading on Windows | `rl/evaluate.py` (`load_policy`) | Passes inference-only `custom_objects` (`_zero_schedule`) to non-`ParallelAgent` SB3 `.load()` calls. Eliminates `PosixPath` warnings across 6 live checkpoints. | [M] |
| 3D viewer opt-in flags and telemetry | `viewer/grand_prix.py`, `viewer/pages.py` | Added `--split-yaw` and `--dirty-air-heating` (gone in 0.2.8: races have both), keeps `cars=16`, and displays `MGU-H direct` (`mguh_direct_power`) on the Engine page. | [P] / [E] |

Measured throughput (64 cars, Spielberg, 50 warmup, 3x400 steps): default `all_effects(corrected=True)` median is 138,050.6 car-steps/s (`[128564.8, 138050.6, 142115.2]`). Opt-in `split_yaw=True, dirty_air_heating=True` median is 139,595.2 car-steps/s (`[123527.0, 144216.5, 139595.2]`).

Additional updates on 2026-12-21:

- **Tyre-plan warm-up fit (`tools/make_tyre_plans.py`, `race/tyre_plans.py`).** Switched the linear fit from fixed `ages[3:20]` to `ages[w:w + 15]` starting at each compound's peak-grip lap (`w = argmin(seconds[:15])`), and skipped paused `LasVegas`. Fixed soft-outlives-hard inversions on Monza, MexicoCity, Montreal, and Monaco; all 23 active circuits now have monotonic wear rates [M].
- **Battery-budget smoothing (`sim/energy_plan.py`, `Budget.update`).** Added `INCOME_SMOOTH = 0.5` [E] exponential smoothing on per-lap measured income (reset on `renew()`) to damp full-store clipping swings. Spielberg 9-lap charge oscillation dropped from `0.0853` (`0.6343` to `0.8112`) to `0.0263` (`diff -1 vs -3`), with per-lap peak deploy between `1.725` and `2.293 MJ` [M].
- **Diagnostic tools.** Added `tools/race_event_log.py` and `tools/race_trace.py` for deterministic full-race logging and single-moment replay.
- **Multi-algorithm 3D grid (`race/field.py`, `viewer/grand_prix.py`).** `trained_field` scans `runs` and `out/cloud_runs` (preferring `runs`, falling back to `latest.zip`) to load all 6 trained algorithms (`FastTD3`, `PPO`, `FlashSAC`, `Apprentice`, `SAC`, `TQC`). `--mixed` fills a 16-car grid with distinct algorithms (2 seats each plus 4 `Rules` cars) and enables full race-control neutralisation when `len(field) >= 8`.
- **3D track details (`track/mesh.py`, `viewer/scenery.py`).** Added 16-car starting grid U-brackets (`build_grid_boxes`), a dark rubbered-in racing groove (`build_rubber_groove`, alpha `0.55`), DRS activation and end lines (`build_drs_lines`), and 150, 100, and 50 m braking marker boards (`build_brake_boards`).
- **Aggressive racing and RL focus (`race/overtaking.py`, `drivers.py`, `conduct.py`, `rl/racing.py`, `train.py`, `tune.py`).** Opt-in `DrivingStyle.AGGRESSIVE` (`--aggressive`, default `STANDARD` bit-identical) and opt-in `--race-focus` (`1.5` pass reward, clean slipstream and battle bonuses, pedal-jerk penalty, tighter pack starts; `tune.EXPERIMENTS["racing_aggressive"]`).
- **Remote cloud training launcher (`tools/cloud_train.py`).** Lazy-loaded Modal runner generating 30 tuning jobs (5 variants times 6 active algorithms, excluding `crossq`, holding out `Silverstone` and `Suzuka`) and 18 multi-seed final jobs with `--upgraded --randomise --race-focus --decay`.

See `docs/CLOUD_RL_PLAN_2026-12-21.md` and `docs/CAR_PHYSICS_ROADMAP_2026-12-21.md`.

## Pit wall and lapping (2026-12-22)

**Pit wall** (`race/rejoin.py`, `race/stint_search.py`, on for every race with pit stops)
- Why cars stopped two or three times behind one safety car: the slow road was subtracted twice, so a stop was free; laps behind the
  safety car counted as full wear and rewarded new tyres in full; the places lost cost nothing; any gain above 0 was enough. Now each
  is counted: slow road once, `SLOW_WEAR` 0.30 of a lap's wear [M] (0.27, 0.36, 0.28 at Silverstone, 0.28 at Monza, 0.44 at Spielberg with its catching-up laps),
  no advantage for new tyres on slow laps, traffic, and 3 s for a stop that staying out would save [E].
- Behind a safety car the seconds of a stop come back in the queue and only places are lost; under the VSC the seconds count [P].
- Traffic: one car ahead costs `faster / p` s, p from the published 11% of laps at 1 s a lap [R], scaled by the overtakes per race of each
  circuit (f1-race-review.com, a private site) [R]; never more than the new tyres would gain. Sources in the file.
- A stop that would be the fastest on a free road waits at most `WAIT_LAPS` 5 laps for a gap in traffic [E]; then the car comes in all the same.
- A plan never fits more sets of a compound than the car has left. Not simulated: sets used up in practice, answers of other teams.
- Lusail: at most 25 laps a set of slicks, laps behind the safety car count [R] (racefans.net, 2025-11-17). In the plan search too.

**Lapping** (`race/closing.py`, corrected car only). Traced: a slow car (flat tyre, just passed by one car) steered back to the line with the
next one 120 m behind and 70 m/s faster; that one saw it as clear of its way until 1 s before. Now a car waits when another arrives
within 3 s [E], a flat car keeps to the pit side, and a driver counts a much slower car on its way to the same path as in the way.
`python tools/lapping_study.py Spielberg 0 20`: made-up field [E], 8 quick cars among 8 slow ones, two on a flat tyre.
Crashes while lapping, 20 seeds each unless said, before -> after: Spielberg 9 -> 0, Silverstone 10 -> 0, Monza 3 -> 1 (50 seeds). Races of 14 laps, 6 seeds
each at Silverstone and Spielberg and 3 at Monza: cars out 33 -> 12, new touches 62 -> 45, passes 922 -> 964. A safety car of 500 s at
Silverstone (seed 3, from lap 10 or 20): 58 and 46 stops -> 16 and 15, no car twice. Left: cars that stop in a
queue behind a car on a flat tyre may still be run into (Monza seed 6).
Traced (Monza, `lapping_study.py` seed 37): the driver on a flat rear tyre stood on the throttle, spun at 59 m/s in Curva Grande and was hit. Now at most
45 m/s [E]. 90 fields (Monza 50, Silverstone 20, Spielberg 20), without -> with: crashes 4 -> 1, cars out 36 -> 21, of which without a touch 28 -> 20;
touches 32 -> 44, most of them one meeting in the first chicane of Monza that comes back with many seeds: a slower car is met more often.

A lapped car off the line that reaches a corner stays off it while the faster one is within 0.6 s [E] (15 m before): Spielberg from
s 500, 5 marshal posts -> 3. Over 13 meetings on four circuits nothing else changed: 1 to 4 posts, 10 s of blue flags in the mean, no contact.

**Out of the pits** (`race/pit_exit.py`, every race with pit stops). A car whose place at the end of the lane was taken stood still at once. Now it eases off
beforehand (12 m/s^2 [E]) and joins behind. 16 cars that all stop within three laps, 3 seeds at each of Monza, Spielberg, Silverstone and Sakhir (196 stops):
sudden losses of over 5 m/s 6 -> 0 (worst 51.7 m/s), cars out within 6 s of leaving the lane 2 -> 0, time in the lane +0.0 s.

**Dives** (`COMMITS` in `race/drivers.py`, corrected car only). A driver went for the inside from 0.26 s behind at the braking point [E], was not beside the other in
the corner and lost 2 s on the worse line. From 0.12 s [E], one car behind another, 4 laps, pass or not: 2 s a lap faster at Spielberg never -> lap 1.4,
at Monza lap 3.2 -> 1.2, 1.5 s faster at Sakhir lap 2.1 -> 1.3; 1.5 s faster at Spielberg and Silverstone still never. With 1 s a lap real cars pass on 11% of the laps [R].

**Back from the pits** (`_soon`, `_joining` in `race/drivers.py`, corrected car only). A car that rejoined kept its distance from the line while the line crossed the road to
the first apex, and went over the white line inside and then outside. It now looks 1.5 s ahead at the edge and uses 80% of the grip until it is within 1 m of the line [E].
16 cars, 3 laps, seed 1, track-limit calls: Budapest 13 -> 0, Singapore 11 -> 0 [M].

**Breaking down** (`race/path_choice.py`). The next car followed the broken one at its speed, stopped behind it and pushed it for 5 to 9 s (Silverstone lap 30, Spielberg lap 41, seed 1).
It is now passed like a car that stands, on the side it does not park on. Eight places on three circuits: nobody touches [M].

**Changing paths** (`race/room.py`, `race/path_choice.py`, corrected car only). Monza seed 3, before and after Ascari: a car 5 m beside the line went for it as it
turned to the car's own side, and was led onto the grass; and a car flat out on the line did not see that the one ahead, on the path beside, had to brake there and
that their paths met. A change that leads past the edge is now refused, and paths are compared in every bend. 24 races of 6 laps, 16 cars (seeds 3 to 8 at Monza,
Spielberg, Silverstone, Sakhir), before -> after: cars touched 22 -> 6, out 2 -> 0, passes 777 -> 757. Open: in 7 to 11% of the laps the driver slides
at 5 m/s sideways into the same bend (Spielberg s 2600, Sakhir s 1850), without leaving the road.

**Pit lanes for everybody** (`data/pit_lanes_osm`, `race/real_pitlanes.py`): the course of 22 lanes comes from OpenStreetMap alone and is
published; limit lines and boxes there are estimates [E], 40 and 56 m off in the median. Where `data/pit_lanes` is present, it wins.

## The realism report (2026-12-22)

`python -m f1sim.realism [--quick] [--circuits Monza Spa] [--against old.json] [--races folder] [--jobs 2] [--out out]` (package `realism/`) prints and writes
`out/realism.json` and `out/realism.md`: how far `f1-2025-calibrated` is from real data on all 23 circuits. Two runs give the same figures.

| Part | Ours | Real | Limit |
|---|---|---|---|
| Lap time | ideal lap with the wings of the circuit on the fastest line (CALIBRATION.md, "Which ideal lap") | best qualifying lap 2023-2025 [M] | 3%, set by the owner |
| Corners: slowest speed and time, slow, medium, fast | same lap | same lap | 5% [E] |
| Straights: speed at their end, top speed | same lap | same lap; the wings were set from it | 5 km/h [E] |
| Braking and driving out | same lap | up to 14 cars per circuit, median of each stop and exit [M]; brake point: same lap | 10%, brake point 10 m [E] |
| Power at the wheels by time at full throttle | flying lap of the race driver, alone, every effect on | 11 cars [M], CALIBRATION.md | 15 kW; over 9 s: 5 kW outside 536 to 574 [E] |
| Pit lane and standing time | one stop; table of `race/slow_stops.py` | race medians [M] | 1.6 s, 0.2 s [E] |
| Tyres: loss per lap, longest stint, pace gaps | `sim/tyre_laps.py` | `realism/tyres.py`, shared with `tools/check_tyres.py` [M] [R] | range over all ways to measure [M] |
| Overtakes, safety cars | only with `--races`: files of `tools/race_event_log.py` | lap times of 20 dry races [M] | 2 per 100 car-laps, 10% [E] |

- `--quick` leaves out everything below the braking row. A circuit takes under a second with a known racing line; a changed car or road needs a new line, about a minute.
- The verdict goes by the mean *size* of the misses, so errors of both signs do not cancel. `?` marks a verdict that the resolution of the data could turn.
- Circuits are grouped: fitted on, check (Silverstone, Suzuka), other measured widths, estimated widths. Each row of the JSON names its source.
- Without `data/reference` or `data/local/openf1` the figures concerned say `no data` and why; the rest is still made.
- Tyre loss, standing time and straights were fitted to the same data they are compared with: a pass there shows that nothing broke, not that it is right.

## Road edges, heights and walls (2026-12-22)

- **Edges that vary along the lap (`tools/build_widths.py`).** Ten circuits had one width all round. Catalunya, Yas Marina and Melbourne now have
  the edges measured on their older layout where the road is the same [M]; Baku and Singapore follow the mapped centre and its lanes [P];
  Jeddah, Imola and Lusail the mapped centre with the published figure [R]/[E]. x, y and all stations
  are unchanged. `data/tracks_v2/widths.json` marks every stretch as measured, derived or estimated.
- **Edges from aerial photos (`tools/measure_edges.py`, 2026-12-28).** Zandvoort (98% of the lap) and Miami (76%) follow the painted lines [M].
- **Height from the air (`tools/build_heights.py`, `tools/raster.py`).** Zandvoort: height and banking from a 0.5 m survey [M]. Austin and Miami, public 1 m lidar [M]. The banking of these two is measured too but
  not in the files, see `data/tracks_v2/SOURCE.md`.
- **The whole car stays inside the walls (`track/road.py`, `least_margin`).** The ideal lap of Monaco, Singapore, Jeddah, Baku and Las Vegas keeps the
  car's centre at least 1.0 m (half a car [R]) from the white line. Elsewhere the centre may still run on the line.

Why this was needed, with numbers: `docs/CALIBRATION.md`, "Why the ideal lap was too fast in slow corners".

## Power unit, weight and the car of 2026 (2026-12-22)

On for `f1-2025-calibrated` (`all_effects(corrected=True)`), because real laps can judge them:
- **Engine power over rpm** (`sim/engine_map.py`): 100 kg/h of fuel at most, 0.009 x rpm + 5.5 below 10,500 rpm [R], friction with rpm
  squared [E]. `tools/check_power.py --pull`, acceleration at full throttle on qualifying laps, mean size of the miss over speed bins in m/s2:
  fit circuits 0.139 -> 0.130, check circuits 0.157 -> 0.143, 16 others 0.086 -> 0.069. By rpm: 0.104 -> 0.049, 0.088 -> 0.124 (worse: 133
  samples above 12,000 rpm), 0.081 -> 0.058. A small gain; most of what is left is not a matter of rpm.
- **The motor on long straights** (`energy_plan.fading_share`): the battery fades out over 0.8 MJ of the plan [E] and the MGU-H feeds the motor to
  the end, within 120 kW and 4 MJ a lap [R]. After 9 s at full throttle: 524 -> 567 kW on the fit circuits (real 564), 529 -> 566 on the check
  circuits (real 539, from 3 samples). Mean error over all spans 40.8 -> 22.4 kW and 32.9 -> 25.5 kW (`tools/check_power.py`). In the
  first 2 s the car still has 15 to 40 kW too much. The motor works as much a lap as before (Spielberg 3.4 MJ), less of it from the store.

No public data can check them. In a bare simulator they are off: `all_effects(fuel_tank=True, sided_damage=True, body_roll=True)`. Races have the first
two since 0.2.8, see "Five more effects in races".
- **Fuel tank** (`sim/fuel_tank.py`): 110 kg move the centre of mass 24 mm back and add 1% to the moment of inertia [P] from an estimated place [E].
- **Uneven damage** (`sim/damage.py`): the side that was hit breaks first; the car leans off it and pulls towards it [E].
- **Roll over kerbs** (`sim/body_roll.py`): a kerb under one side lifts that side; heights come from `track/kerbs.py` through RunOff. Leans up to
  0.9 degrees on a lap of Spielberg.
None of the three changes the lap of the careful rule driver by more than 0.01 s (Spielberg, Silverstone; 10 and 100 kg): they show at the limit.

**`f1-2026`** (`car/rules_2026.py`, sources there): use `BatchSim([circuit], n, race_car("f1-2026", circuit), wearing=True,
effects=all_effects(corrected=True, rules_2026=True))`. The rules are [R]; it takes tyres, brakes and aero shape from `f1-2025-calibrated`. Downforce is 30% down, the
one of two published figures (15, 30) that the poles of the fit circuits ask for. `python tools/check_2026.py`, ideal lap against pole:
2026 -2.1% on average since the grip of 2026-12-23 (-3.6% before). What the new rules cost, ours less real: -1.2% on the fit circuits, -1.4% on Spa, Silverstone, Suzuka and
Melbourne (-1.8 and -1.4% before): our car of 2026 is still too fast, most of all at Monza (0.5% slower than in 2025; really 3.8%). Likely causes, not separated: energy that
real cars must save and a plan that is too good, drag, and tyres. **Races** (`full_race(circuit, 16, laps, "f1-2026")`, or the window with `--car f1-2026 --cars 16`; since 2026-12-23): all effects of the
corrected car but the turbo, `Motor2026` in place of PowerUnit's battery modes, 0.23 kg of fuel per km and a tank of 70 kg [R], and `override` right
behind a slower car. In five races of 6 to 8 laps at Spielberg, Monza and Budapest 78 of 80 cars finished [M]. Two things had stopped them. The
driver had practised without most effects. And the motor does most of the rear braking, so the rear discs went cold; the model took that for weak rear
brakes, the driver pressed harder, and the car went into slow corners on its front tyres and spun. Now only what the discs brake depends on their
heat [P]. Battery: 58 to 62% on average in races of six laps, about 30 to 60% once the full store of the start is used. Not there: battery modes for a
person who drives it, teams that differ, start rules of 2026, a turbo model, zones as the FIA draws them.

## How drivers use the battery (2026-12-23, after 0.2.0)

On for `f1-2025-calibrated` and `f1-2026`; `race/battery.py` says how much to keep, `sim/energy_plan.py` where on the lap to spend it.

| When | Aim | Basis |
|---|---|---|
| Free air | half full, 40% of the distance made up each lap | [E] |
| Within 1.5 s of the car ahead or 0.6 s of the car behind | down to 20%, then slowly up to 65%, then down again | [E] |
| Last three laps | empty at the flag | [E] |
| `f1-2026`: right behind a slower car | `override` on, above 20% charge | [R] rule, [E] choice |

Teams do not publish the charge of their batteries, so the levels are estimates; the limits (4 MJ store, 4 MJ out and 2 MJ in a lap) are rules.

Measured [M] in 17 pairs of races of 12 laps, 16 cars, on Spielberg, Monza, Sakhir and Austin: mean charge 81% -> 47%, time above
90% charge 41% -> 12% (safety cars and the start). Places changed on the road after lap 1 (7.2 and 7.4 a race), contacts (2.3 and 2.5) and
race times did not change measurably. One car alone, by battery energy spent a lap: the first 2 MJ bring 1.9 s in Monza and 0.8 s in Spielberg and
Budapest, the next 2 MJ 0.55, 0 and 0.1 s. A lap without battery loses more than a full one wins, so the store fills slowly.
Cars that reached Monza's first chicane level after such a pass brushed wheels at its apex in 3 of 5 two-car trials: at the edge of the road
one car cannot give way any further. The other car now gives what it cannot (`race/room.py`, `beside`): 0 of 6 trials touch.

## Five more effects in races (0.2.8)

Races of `f1-2025-calibrated` and `f1-2026` (`race/full_race.py`, list `IN_RACES` in `sim/full.py`) now have effects that were finished but off: split grip that turns
the car, hot air from the car ahead into the engine, less brake cooling behind another car, fuel that moves the weight, and damage on one side that pulls.
All sizes are [E]. Not in the simulator that models are trained in, `f1` or `f1-2025`.

**Split grip was corrected first** (`_pulls_apart` in `sim/wheels.py`). It shared the push of an axle by the grip under each tyre and so turned the car at the lightest touch of a pedal with one wheel on
grass. Brakes and an open differential push both sides alike until one tyre slides [P]; only what that one cannot hold goes to the other. With the old formula a lap with keys alone ended at
Spielberg after 6% of the way, with the new one it is driven to the end.

One car alone, laps 2 to 4 at Monza and Spielberg [M]: each effect changes a lap by 0.05 s at most.

Races of 16 cars over 5 laps with the fastest cars at the back, 21 pairs with and without the five at Spielberg, Monza and Suzuka [M]: 3 contacts against 9, 2 cars out in
both, and the same finishing times. So few contacts prove no gain, only that nothing got worse.

Two finished effects stay off:

- **Body roll over kerbs.** The rule driver laps Spielberg 0.1 to 0.4 s slower with it, and 0.3 to 0.8 s slower after practising with it: he keeps off the kerbs of the fast right-hand bends 6 to 10.
  Nothing public says that real cars lose so much there, so the push of a kerb has to be measured first.
- **Wheels that lock** (`Realism.lock_ups`). In 2 of 3 passes at Monza the attacker touched the other car, in none without it: rule drivers do not allow for their own braking errors when they attack.

## Brakes, thin air and side wind (2026-12-23, after 0.2.0)

On for `f1-2025-calibrated`. `f1-2026` takes only the braking force; `f1` and `f1-2025` keep every bit.

| Part | Where | What it does | Basis |
|---|---|---|---|
| Braking force from timed stops | `realism/stops.py`, `calibrate.py --brakes`, `car/params.py` (`brake_grip` 0.74) | 7% less braking; what it improves and what it worsens: [CALIBRATION.md](CALIBRATION.md) | [M] stops, [F] force |
| Thin air cools less | `sim/weather.py` (`Weather.cooling`), `CoolingParams.thin_air`, `DiscParams.thin_air` | radiators and brake discs lose cooling with the density to the power 0.8: 20% in Mexico City. `full_race` opens the bodywork to make up for it (`openings_for`), at most 15% more air for 1.5% more drag | [P] |
| Slipstream that reaches 300 m | `race/wake.py` (`TOW`), `Race.wake_tow` | drag saved 0.15 x (1 + gap / 20 m)^-0.9, downforce lost at least as much; replaces an estimate that ended at 150 m | [F] on 70 races |
| Side wind moves the wake | `race/wake.py` (`drift`), `Race.wake_wind` | slipstream and dirty air drift by crosswind times gap over speed: 1.7 m at 30 m, 70 m/s and 4 m/s of wind | [P] |

Tyres do not feel the thin air: their wear was fitted to races in the air of each circuit. The turbo at altitude is left out, too.

## Tyres of 20 races, single brake discs, lock-ups (2026-12-22)

| What | Where | Default | Marks |
|---|---|---|---|
| How fast each circuit uses up tyres, from 20 dry races instead of 12 | `car/compounds.py` (`measured`), `realism/tyres.py`, `tools/fit_tyre_roads.py` | on for `f1-2025-calibrated` | [M] losses, [F] one factor per circuit |
| Pit wall plans in the usual weather of each circuit | `tools/make_tyre_plans.py`, `race/tyre_plans.py` | on | from the simulated tyres |
| Temperature of each brake disc, channels `brake_temp_fl` to `rr` | `sim/discs.py`, `sim/brake_use.py` | on; changes nothing else | [P] shares, [E] ducts |
| Brake ducts `Discs.fit`, less air behind another car | `all_effects(dirty_air_brakes=True)` | on in races since 0.2.8 | [E] |
| Wheels that lock, drivers whose foot errs | `Realism(lock_ups=True)`, `sim/flat_spots.py`, `race/pedal_feel.py` | off | [P] when, [E] sizes |

The discs of one axle stay within 2 C of each other in a clean race: both calipers press equally, and a gap opens only past the limit of a tyre.
What the tyre data can and cannot say: `docs/CALIBRATION.md`, "Tyre life".

## The driver of the corrected car (2026-12-23)

`f1-2025-calibrated` and `f1-2026` only (`limit_plan.is_sharp`); `f1` and `f1-2025` keep the old driver to the bit.
- **Plan** (`sim/limit_plan.py`): the speed profile counts the drag of the turned front tyres and what the rear can still push at the front's limit;
  the road's edge comes from `track/kerbs.py`: kerbs are used up to 3.5 cm high, half a car stays clear of walls [E].
- **Hands** (`sim/hands.py`): the wheel sets the slip of the front tyres, with feedback on yaw and on the rear; the throttle eases when the rear
  steps out more than the bend needs [E: gains].
- **Practice** (`sim/practice.py`): 24 copies try a little more or less grip in every braking and every exit; the fastest clean one is kept and
  checked from disturbed starts. Takes one to three minutes the first time, then `data/cache/practice` has it.
- **In a race** (`race/room.py`): cars side by side leave 2.7 m between their middles [E]; nobody moves to a path that needs over 85% of the grip [E].

Flying lap alone, fresh tyres, against the car's own ideal lap [M, `tools/measure_driver.py`]: Spielberg +4.9 -> +0.8%, Monza +5.3 -> +0.9%,
Budapest +6.5 -> +1.0%, Sakhir +4.8 -> +0.6%; not used for tuning: Silverstone +5.4 -> +1.4%, Suzuka +5.7 -> +1.5%, Monaco +4.9 -> -0.6%,
Jeddah +5.8 -> +1.5%. The ideal lap is that of a point without the drag of turned tyres, so zero is not the true limit.
These are laps of the old grip. With the one below the driver is 0.5 to 1.7% off the ideal lap (Monaco -0.2%).

## Grip and downforce of the corrected car (2026-12-23)

`f1-2025-calibrated`, and through it `f1-2026`. The car had too little downforce and hid it with too much tyre friction, so slow corners were too fast.
Values, sources, tables and what failed: `docs/CALIBRATION.md`, "Grip and downforce of 2026-12-23".
- **Car** (`car/params.py`): downforce area 5.6 -> 7.9 m2 [R], load sensitivity 9.2e-5 -> 8.75e-5 /N [R], friction x 0.85 [F, four circuits]; traction and brake
  shares changed so that the measured forces stay [M].
- **Result** [M]: ideal lap -2.9 -> -1.3% on 23 circuits, driven lap -1.8 -> -0.1% on eight. Slow corners are still too fast, most of all in Sakhir: 9% in `validate_corners` (13% before), 6% over the 23 circuits of the realism report.
- **Springs** (`sim/ride.py`) get stiffer with the downforce area, so the car rides as high as before [E].
- **Clock** (`validate_traces.CLOCK_S`): OpenF1's speeds come 0.06 s after its positions [M].
- **Report** (`realism/lap.py`): between walls the whole ideal car stays inside, as everywhere else in the program.
- **Tyres**: asphalt factors and pit wall plans made again for the new car.
- **Starts** (`race/starts.py`): with a free road the clutch, no longer the careful foot of the new driver, sets the throttle up to 100 km/h, at 0.98 of the traction
  [F]: 0 to 100 km/h in a median of 3.2 s (published 3.1 to 3.2; 3.3 with the old grip, 3.55 with the new one before this).
- **Practice** (`sim/practice.py`): a part of the lap that keeps going wrong now brings down the braking before it too. Without this the new car never got
  through Mexico City's first corners.

Practised driving is stored per car: the first run on each circuit takes one to three minutes again.

## Teams, practice, qualifying and starts (2026-12-23)
Opt-in: `python -m f1sim.season new --teams`, `TeamSimulator` or `realism=GRAND_PRIX`. Method, tables, checks and what failed: [TEAMS.md](TEAMS.md).

| Feature | Switch | Evidence | Check |
|---|---|---|---|
| Eight teams with their own drag, downforce and power, drivers apart | `team_cars` | 23 qualifying sessions and speed traces of 2025 [M] [F] | 8 held-out circuits: mean gap per team within 0.11% of a lap |
| Practice, wings per team, parc ferme, sets of tyres | `TeamSimulator` | sets and sessions [R], what teams know [E] | error of the wing level falls with each session |
| Qualifying on a shared road, 16-12-8 cars | `TeamSimulator` | format [R], steps between segments [F], the rest [E] | spread and steps against 2025, `tools/measure_qualifying.py` |
| Formation lap | `formation_lap` | order [R], speeds [E] | temperatures at the lights |
| Queue behind the safety car, rolling restart, DRS a lap later | `rolling_restart` | gaps and lap times of 18 races [M], DRS [R] | the field closes up to about 0.6 s between cars |

## The race window: sound, map, wheel, season, keys (2026-12-23)

They read the simulation and never write to it: the same race with and without them is equal to the bit (`tests/test_race_view.py`).

| What | Where | Key | Marks |
|---|---|---|---|
| Sound made while you watch, no recordings: engine at three firings a turn (V6 four-stroke [R]), turbo and motor whine, gear changes, tyres, kerbs, gravel, wind, wheel guns, other cars with distance and Doppler at 343 m/s [P] | `viewer/sound_bank.py` (loops), `sound_mix.py` (what is heard), `sound.py` (speakers) | `N`, `[`, `]` | loudness and timbre [E] |
| Start lights on the gantry before the grid, and as a panel at the top; then the reaction time of the followed car. Times from `race/starts.py` [R], shape of the lamps [E] | `viewer/start_lights.py` | - | - |
| Track map: cars in team colours, sectors, pit lane, yellow flags, safety car | `viewer/track_map.py` | `O` | - |
| Timing tower: one column, a click on its heading changes it (interval, leader, last lap, best lap, laps and stops); penalties still to be served in red | `viewer/tower.py`, `timing.py` | click | - |
| Car damage: top view with every part in green, amber or red, and which tyre is flat | `viewer/car_panel.py`, `car_picture.py` | - | amber and red limits [E] |
| Pit stop: clock, time in the lane, every wheel, tyres, places, and the lamps over the box | `viewer/pit_clock.py`, `pit_panel.py`, `pit_lights.py` | - | shape and place of the lamps [E] |
| Your keys, on the right while you drive; a key lights up while it is held | `viewer/key_panel.py` | - | - |
| Steering wheel: the display stays upright while the wheel turns; rev and flag lights, gear, speed, delta, lap, place, brake balance, battery, mode, DRS; pedals and tyres beside it; on board or while you drive | `viewer/cockpit.py` | `I` | every value is a telemetry channel; wheel turns 10 times as far as the front wheels [E]; lights end at 11,700 rpm, where the car changes up [M] |
| Season: calendar and both tables, one JSON file, the FIA points of `race/points.py` [R] | `viewer/season_race.py`, `season_panel.py`; `--season [FILE]` | `Y` | - |
| List of keys, made from the table that handles them | `viewer/keys.py`, `key_help.py` | `H` | - |

Without an audio device the window is silent and otherwise the same. `tools/render_sound.py` writes a WAV and compares its spectrum with rpm / 60 x 3.
The other sessions of a round run in a thread of the same process, so frames are slower meanwhile; at a circuit where the driver has not practised yet it takes minutes.

## The race window as television (2026-12-23)
Pictures only: no physics, no reward and no driver depends on them, and `tests/test_race_picture.py` checks that a race
with and without a window is the same to the last bit. Light, colours, camera places and distances are set by eye [E].

- **Car** (`viewer/car_body.py`, `car_shape.py`, `car_paint.py`): 5.6 m long, 2.0 m wide, 3.6 m between the axles [R], four
  elements in front, two behind. One mesh for all cars in three levels of detail; the shader turns wheels, opens the DRS flap,
  drops a lost nose, lets hot discs glow (`car_state.py`) and paints emblem, name and number where `decals.py` says.
- **Safety car** (`safety_car.py`): where `race/control.py` has it, orange lights on until it is called in [R B5.13.6], then
  into the pit lane. No maker's shape or name.
- **Cameras** (`C`): chase, television, helicopter, onboard. `tv_cameras.py` puts a tower behind the barrier for every 130 to
  330 m of road, outside bends and where nothing stands in between; it pans, zooms and cuts to the next. Invented places [E].
- **Light** (`race_day.py`, `look.py`, `scene_light.py`): the sun stands as it did 30 minutes into the 2025 race [P]. Sakhir,
  Jeddah, Singapore, Las Vegas and Lusail are dark and floodlit, Yas Marina is at dusk. Two maps of shadows: cars, and
  what stands still (`sun_map.py`, drawn again every 45 m).
- **Surfaces** (`world_shader.py`): grain, patches and seams from one texture; rubber lies round the racing line at the
  height of the road (`tests/test_road_picture.py`). Lamps are mirrored in a wet road.
- **Smoke, dust, sparks** (`particles.py`): from locked or sliding tyres, cars beside the road and a grinding plank.
- **Quality** (`--quality low|medium|high`, `Q`, `quality.py`): low has no shadow maps and no second pass. Anti-aliasing and
  the number of trees change with the next circuit.

Spielberg, 16 cars, chase view, [M] on a processor only: before 51 draw calls and 413,000 triangles in sight, 0.17 ms of
Python per frame for `RaceView.draw`; now 43 to 44 calls, 308,000 (low) to 356,000 triangles, 0.6 to 0.8 ms. The passes for
shadow maps are not in these counts. **Frames per second on a real graphics card are not measured**; drawn by the processor,
low takes about as long as before (0.4 s at 960 x 540 from behind a car), medium and high 6 to 8 times as long there and
over 20 times from a television camera, so a machine without a graphics card needs low.
