# Calibration of the car "f1-2025-calibrated" against real laps

Measured 2026-12-20. The car "f1-2025" was left as it is: old results and trained drivers belong to it.

    python -m f1sim.realism                       every error of the car that races, on all circuits, with a limit for each (see FEATURES.md)
    python -m f1sim.calibrate                     the calibrated car: ideal and driven laps against real ones
    python -m f1sim.calibrate --car f1-2025       another car
    python -m f1sim.calibrate --tyres             the fit of the tyre grip (some minutes)
    python -m f1sim.calibrate --brakes            the fit of the braking force (some minutes)
    python -m f1sim.validate_car --proposed       the ideal lap only, with more detail
    python -m f1sim.validate_car --fit            the fit of power, drag, flap, brakes and traction

The figures here are fitted to OpenF1 laps (openf1.org). The raw laps are not in this repository; fetch them for your
own use with `tools/fetch_real_laps.py`.

There were three rounds; the last one is described first. Round 1 set power, drag, flap, brakes and traction, and left the tyres alone because our racing line
was too slow to judge them. Round 2 came after the line of least lap time (`track/fast_line.py`). It is made anew for every car
tried, and the car is judged twice: by its ideal lap and by the lap that our rule-based driver drives.

## Braking force (after 0.2.0)

`brake_grip` 0.80 -> **0.74** [F], for `f1-2025-calibrated` and through it `f1-2026`. Method: `realism/stops.py`, `calibrate --brakes`.

**The old figure was wrong, not the brakes.** The report said that the hardest braking was 7% too weak. It compared one lap's highest reading at about 4 samples a second. Read that way the
ideal car, which brakes with 5.1 g, shows 4.4 g, and single real laps vary from 3.7 to 6.0 g between circuits [M]. That figure no longer has a verdict. The whole time of a stop, as the median
of up to 14 cars, says the opposite: the car stopped in too short a time at every speed.

Time of a stop, ours against real, 0.80 -> 0.74, mean error (mean size) in %:

| km/h | All circuits | Check circuits after |
|---|---|---|
| 300-250 | -5.0 (11.5) -> -1.2 (11.4) | -18.2 |
| 250-200 | -5.7 (13.1) -> -1.9 (12.8) | -12.8 |
| 200-150 | -7.4 (11.7) -> -0.5 (12.0) | -1.4 |
| 150-100 | -9.4 (17.9) -> -4.4 (16.3) | -25.4 |

The bias goes, the scatter does not. The fit circuits ask for 0.742, and for 0.723 to 0.754 without one of them. The check circuits, which took no part, ask
for 0.638, but they have only 5, 8, 5 and 2 stops in the four spans, so -25.4% rests on two.

**How sure this is.** Not very; 0.74 to 0.80 can all be defended. From 260 to 160 km/h the median of many cars is -3.4 ± 1.4% at 0.80 and +1.7 ± 1.4% at 0.74 (standard error, 63 stops), but the fastest car
of each circuit alone gives +0.3 ± 2.4% and +5.8 ± 2.4%. If only the fastest drivers used all of the brakes, 0.80 would be right. The order of qualifying does not show that: over the four spans no pair of
places differs steadily from the median car. So all cars were used.

**What got worse.** On the single reference laps, braking from 260 to 160 km/h goes from +0.2 to +5.2%, and the car brakes 3.6 m too early instead of 0.7 m (mean size 9.8 -> 11.2 m).

**In races** (16 rule-based cars, the same seeds before and after, so with all the changes after 0.2.0). Contacts: in 9 of 42 short races before, 8 of 40 after. On the first lap a third fewer places change
(-12 ± 3 per race over 24 pairs); the wind plays no part in that, and with 0.80 it goes away. Overtakes on green laps in three pairs of full races: 11 and 4 in two, 19 and 47 in the third, so three
pairs decide nothing. The median lap at Spielberg is 0.7 s slower (one race).

**Tyres after it.** The search for the racing line ended on another line of nearly the same time on some circuits (Zandvoort, Catalunya, Singapore, Suzuka), which moved the simulated wear by up to a
third. So the road factors of `car/compounds.py` and the tyre plans were fitted again: 35 of 42 losses in the measured range, 38 over all ways to measure, 11 of 22 pace gaps (35, 38 and 12 before).
Whoever changes the car must run `tools/fit_tyre_roads.py` and then `tools/make_tyre_plans.py`.

**Tried and not kept** (cost of the misses on the fit circuits, then the check circuits; friction fitted again each time):

- Tyre friction that levels off above the 6000 N to which it is published: 41.5 -> 43.3, 16.8 -> 17.5. Levelling off at 9000 N changes nothing.
- A free load sensitivity, and less downforce at low speed: no less scatter in slow corners (10 to 11%). The roads do not explain it either, see "Slow corners in Sakhir".
- More or less engine power: the pull on straights gives 618 kW on the fit and 632 kW on the check circuits; the car has 625.
- A rear wing that bends at high speed: above 310 km/h the car already pulls slightly too hard.

## One best temperature for all dry tyres (2026-12-23)

Real compounds have different working ranges; Pirelli last published them for 2019 (`car/compounds.py`). Moving the best temperatures apart like the middles of those ranges (+14 C for the
C1 to -14 C for the C6 around the 101 C of today), fully or in part, with the roads fitted again each time (`tools/fit_tyre_roads.py`), against real races [M]:

| Moved apart by | Losses per lap in range, of 42 | Pace gaps in range, of 22 | Gaps in range if the grip steps were fitted again too, at best | Scatter of the gaps |
|---|---|---|---|---|
| 0 (as it is) | 35 | 11 | 20 | 0.29 s |
| 30% | 33 | 5 | 18 | 0.49 s |
| 60% | 30 | 5 | 13 | 0.75 s |
| 100% | 30 | 5 | 10 | 1.12 s |

Worse at every step, so one temperature stays. The likely reason: teams set pressures and blankets so that each tyre comes near its own range, which the simulator does not do.

## Slow corners: a known limit (2026-12-23)

Measured again against up to 14 cars per circuit, 182 corners, ours read at the samples of each car, median over the cars [M]. The error is real, not a matter of one lap: the 14 cars differ
by 2 to 3% among themselves.

| Slowest speed of the real cars | Corners | Ours, mean (mean size) | Time over 120 m, mean (size) |
|---|---|---|---|
| below 85 km/h | 27 | +9.3% (12.1) | -2.9% (7.3) |
| 85 to 130 km/h | 68 | +6.7% (10.2) | -3.9% (7.3) |
| 130 to 190 km/h | 54 | +6.0% (8.4) | -4.3% (6.6) |
| 190 to 250 km/h | 33 | +3.1% (5.8) | -3.5% (5.7) |

On the 90 corners below 190 km/h with measured widths the error follows neither the angle of the bend, its tightest radius, a bend before or after, nor the braking before it (rank correlation
at most 0.14, driving out -0.22). Two ideas were tried on whole ideal laps, corners below 190 km/h, and both failed: it does not come down where it is largest.

| Mean error (mean size), lap | Sakhir | Monza | Austin | Melbourne |
|---|---|---|---|---|
| as it is | +16% (16), 85.7 s | +5% (5), 79.1 s | +4% (5), 90.9 s | +14% (17), 71.8 s |
| turning the nose costs 10 times as much | +17% (17), 85.7 s | +2% (2), 79.7 s | +5% (6), 91.2 s | +10% (14), 72.2 s |
| 50 times as much | +13% (14), 86.3 s | 0% (2), 80.4 s | +4% (7), 92.0 s | +7% (11), 72.9 s |
| line kept 0.5 m further inside | +14% (14), 86.1 s | -2% (2), 80.2 s | +3% (5), 91.4 s | +10% (16), 72.6 s |
| line kept 1 m further inside | +10% (12), 86.9 s | -7% (7), 81.3 s | +1% (4), 92.1 s | +7% (14), 73.7 s |

What helps Sakhir makes Monza wrong. So the car stays as it is. Worst with measured widths: Melbourne 4,163 m (+36%), Sakhir 2,742 and 2,276 m; with estimated widths Baku 3,770 m (+85%),
Singapore 3,058 m and Monaco 2,126 m, where the road edges are the first thing to check.

**Where in the corner the error sits (2026-12-28).** Best qualifying laps of up to 14 cars on 22 circuits, every car lined up on its own slowest place, ours read at the same samples [M]:

| Ours against real | 60 m before | 40 m before | Slowest place | 20 m after | 40 m after | 60 m after |
|---|---|---|---|---|---|---|
| below 85 km/h, 27 corners | +4.8% | +5.6% | +7.4% | -0.7% | -2.3% | -1.3% |
| 85 to 130 km/h, 66 corners | +4.5% | +3.7% | +4.0% | -1.5% | -3.2% | -2.6% |
| 130 to 190 km/h, 44 corners | +1.1% | +2.4% | +7.3% | +4.1% | +3.5% | +2.4% |

- **Not simply too much grip:** below 130 km/h that would make our car too fast after the corner as well, and there it is too slow.
- **Real cars turn earlier.** From the position feed (57 corners below 130 km/h), they do most of their turning about 15 m before the slowest place and then drive out almost straight. Our ideal line turns evenly around it.
- **The feed is not to blame.** Its speed agrees with the distance between its positions within 1% in braking and driving (335 laps), so it is no wheel speed with slip in it; both clocks agree within 0.1 s.
- **Tried: less traction while turning.** With 0.8 to 1.8 g of side load, real cars pull out with half to three quarters of our force (median), but the best tenth of them reaches ours. With such a limit
  (exponent 1.4 in place of the friction circle's 2) the slowest speeds stayed: Sakhir +15.3 to +15.9%, Budapest +5.3 to +4.0%, and the way out became 4 to 9% too fast. Left out.
- A line drawn through the positions themselves is too rough to drive on (laps 20 to 60% slower).

So the open question is why the ideal line does not turn as early as real cars do. Until that is known, slow corners stay a known limit.

## Slow corners in Sakhir: not the road (2026-12-23)

Question: does a wrong road make our car 5 to 27% too fast in the six slow corners there? Checked with the car that brakes with 0.74, against the median of the cars' best laps, a new racing line for
every variant. The road was not changed. Slowest speed in km/h, corners named by their place in m:

| Variant | Lap, s | 752 | 1550 | 2276 | 2742 | 4128 | 4938 |
|---|---|---|---|---|---|---|---|
| Real cars, median (lap: the fastest) | 89.17 | 68 | 124 | 78 | 76 | 142 | 130 |
| As it is | 85.72 | 80 | 132 | 95 | 100 | 175 | 145 |
| Road centre from the map, same width | 85.96 | 74 | 128 | 96 | 93 | 175 | 153 |
| 2 m of room to both white lines | 88.23 | 74 | 123 | 90 | 89 | 167 | 125 |
| 4 m of room | 91.39 | 63 | 113 | 85 | 75 | 140 | 105 |
| Tyre friction 90% | 89.57 | 75 | 121 | 90 | 93 | 158 | 134 |
| Tyre friction 80% | 94.47 | 71 | 113 | 84 | 87 | 144 | 124 |

- **Centre:** the mapped road (OpenStreetMap) lies up to 6 m from ours in these bends, but gives back 0.24 s of the 3.45 s and leaves 2276 and 4128 as they are.
- **Width:** at 2276 even 4 m less on both sides of a 14 m road is not enough, while 1550 and 4938 are then far too slow. No believable width does it.
- **Grip:** the friction that repairs the lap (90%) leaves three corners 11 to 23% too fast. One factor cannot do it.
- **Elsewhere:** over 56 slow corners on 12 circuits with measured roads, the speed error does not follow the distance between our road and the map (rank correlation 0.12 to 0.14, p over 0.3) or the
  width (0.07). The mean is +4.2%, and +2.8% without Sakhir.

A search for the line that ends elsewhere moves a slowest speed by about 5 km/h, so single cells are no finer than that. Not known: what real cars do in those three corners. The positions in the feed do
not show their line. Published onboard video or a survey of the painted lines could.

## Grip and downforce of 2026-12-23

This replaces the tyre grip of round 2. Everything below "Result" about grip, and every table made with it, is history and kept for the reasons.

**The error.** The car had too little downforce and made up for it with too much tyre friction. That gives the right speed in fast corners
and too much in slow ones, where there is little downforce. Two circuits hid it: Monza is driven at full throttle for 60% of the lap, and at Spielberg all
seven corners came out too slow, probably a fault of the road, which made up for the grip. Two assumptions kept it in: the downforce was "cannot be told from tyre grip" and left at 5.6 m2,
and the size of the grip rested on where a real driver stands between our old driver and the ideal lap, from three drivers on one circuit.
The new driver shows that a good one laps within 0.5 to 1.7% of the ideal.

| Number | before | now | Source |
|---|---|---|---|
| `lift_area` | 5.6 m2 | **7.9 m2** | [R] mean of two. Downforce equals the car's 795 kg at about 150 km/h (Mercedes, [mercedesamgf1.com](https://www.mercedesamgf1.com/news/feature-downforce-in-formula-one-explained)): 7.5 m2. Lift coefficient of a 2025 car about 5.5 on 1.5 m2 (P. Symonds, [autosport.com](https://www.autosport.com/f1/news/what-f1-technical-directors-mean-when-they-talk-about-points-of-downforce-/10742951/)): 8.25 m2 |
| `mu_load` | 9.2e-5 /N | **8.75e-5 /N** | [R] peak friction 1.80 at 2000 N, 1.45 at 6000 N ([ora.ox.ac.uk](https://ora.ox.ac.uk/objects/uuid:db0437cc-0b4f-495d-96d5-524ea4bfda5e/files/m0745125c68504d40553beb40568db35a), table 3) |
| `mu_front`, `mu_rear` | 2.06, 2.24 | **1.75, 1.90** | [F] the only number fitted, one factor for both. Published at the same 3000 N: 1.71 (as above); 1.85 and 2.15 with a sensitivity of 5e-5 ([TUMFTM](https://raw.githubusercontent.com/TUMFTM/laptime-simulation/master/laptimesim/input/vehicles/F1_Shanghai.ini)) |
| `brake_grip`, `traction` | 0.774, 0.85 | **0.80, 0.92** | the measured force is unchanged on average from 108 to 288 km/h. `brake_grip` is 0.74 since, see "Braking force" above |

Most grip in a corner, in g: 2.1 at 72 km/h (was 2.3), 2.5 at 108 (2.7), 3.6 at 180 (3.7), 4.8 at 252 (4.9), 5.3 at 306 (5.8).

**The fit** (`python -m f1sim.calibrate --tyres`). Every corner of the four fit circuits counts with its slowest speed and its time, against a driver who
loses 1% to the ideal lap [E]. Factor on the old friction: 0.851, and 0.852, 0.852, 0.828, 0.865 without Monza, Budapest, Spielberg, Sakhir (the round before spread from 0.84
to 0.91). Asked alone, on fixed lines, the check circuits want 0.852 and the 13 others 0.834. Lap time was not fitted.
The tool gives it as a share of "f1-2025": 0.739 (0.725 to 0.755 without one circuit), so 1.75 and 1.91.

**The best confirmation was not planned.** The four circuits between walls, judged with the whole car inside the walls, used to be 3.4 to 3.7% too fast. They took no
part in any choice, and are now at -1.4 to -2.1%.

Ideal lap against the real one, and the error of the slowest speed per kind of corner in %, before -> now. Over all 23 circuits -2.9% -> **-1.3%**
(a driver near the limit should give -1%), mean size 2.9% -> 1.7%.

| Circuit | Group | Real, s | Before | Ideal now, s | Now | Slow | Medium | Fast |
|---|---|---|---|---|---|---|---|---|
| Monza | fit | 78.79 | -0.8% | 78.98 | **+0.2%** | +11 -> +6 | +4 -> +4 | -1 -> -1 |
| Silverstone | check | 84.89 | -2.2% | 84.01 | **-1.0%** | +9 -> +6 | -5 -> -6 | -2 -> -2 |
| Spa | other | 100.56 | -0.2% | 101.59 | **+1.0%** | -2 -> -7 | -2 -> -3 | +1 -> +0 |
| Suzuka | check | 86.98 | -3.1% | 85.91 | **-1.2%** | +8 -> +7 | +3 -> +1 | +8 -> +1 |
| Melbourne | other | 75.10 | -5.6% | 71.70 | **-4.5%** | +8 -> +4 | +15 -> +13 | +18 -> +16 |
| Catalunya | other | 71.38 | -3.4% | 69.80 | **-2.2%** | -1 -> -3 | +9 -> +9 | +4 -> +2 |
| Budapest | fit | 74.89 | -3.0% | 73.61 | **-1.7%** | +5 -> +1 | +4 -> +3 | +5 -> +3 |
| Spielberg | fit | 63.97 | +0.6% | 65.03 | **+1.6%** | -5 -> -9 | -4 -> -5 | -5 -> -6 |
| Sakhir | fit | 89.17 | -5.5% | 85.47 | **-4.1%** | +25 -> +24 | +11 -> +7 | +8 -> -1 |
| YasMarina | other | 82.21 | -2.1% | 81.60 | **-0.7%** | +11 -> +7 | +6 -> +4 | - |
| Montreal | other | 70.90 | -1.3% | 71.05 | **+0.2%** | +7 -> +1 | +3 -> +1 | - |
| Austin | other | 92.33 | -3.6% | 90.53 | **-1.9%** | +5 -> +3 | -0 -> -3 | +8 -> +5 |
| Monaco | estimated widths | 69.95 | -3.7% | 68.99 | **-1.4%** | - -> +7 | - -> -6 | - |
| Singapore | estimated widths | 89.16 | -3.4% | 87.43 | **-1.9%** | - -> +8 | - -> +4 | - -> -14 |
| Jeddah | estimated widths | 87.29 | -3.4% | 85.48 | **-2.1%** | - -> +4 | - -> +14 | - -> -5 |
| Baku | estimated widths | 100.20 | -3.5% | 98.38 | **-1.8%** | - -> +20 | - -> -13 | - |
| Shanghai | other | 90.64 | -1.7% | 90.63 | **-0.0%** | +4 -> -1 | -4 -> -5 | - |
| MexicoCity | other | 75.59 | -5.3% | 73.07 | **-3.3%** | +10 -> +5 | +14 -> +12 | - |
| SaoPaulo | other | 69.51 | -4.7% | 67.17 | **-3.4%** | +9 -> +7 | +13 -> +11 | +8 -> +6 |
| Imola | estimated widths | 74.67 | -2.7% | 73.66 | **-1.3%** | +1 -> -3 | +12 -> +8 | +0 -> -1 |
| Lusail | estimated widths | 79.39 | -1.6% | 79.64 | **+0.3%** | +6 -> +2 | +3 -> -1 | +2 -> -1 |
| Miami | estimated widths | 86.20 | -4.0% | 84.15 | **-2.4%** | +20 -> +13 | +8 -> -1 | -2 -> -7 |
| Zandvoort | estimated widths | 68.66 | -1.7% | 69.27 | **+0.9%** | +11 -> +5 | +3 -> -3 | -1 -> -5 |

(Between walls "before" is the lap of the 2026-12-22 table with the car inside the walls; the report judges it that way now.)

Mean over corners, in brackets the mean size, `python -m f1sim.realism --quick`:

| | Fit: before | now | Check: before | now | All 23: before | now |
|---|---|---|---|---|---|---|
| Lap time | -2.2% (2.5) | -1.0% (1.9) | -2.6% (2.6) | **-1.1% (1.1)** | -3.5% (3.5) | -2.0% (2.3) |
| Slowest speed, slow corners | +10.3% (12.4) | +7.1% (10.8) | +8.6% (10.8) | +6.1% (**11.2**) | +13.1% (14.6) | +9.2% (12.1) |
| Slowest speed, medium corners | +5.5% (6.7) | +3.8% (5.9) | +1.2% (3.7) | -0.6% (3.0) | +7.5% (9.4) | +5.2% (8.2) |
| Slowest speed, fast corners | -0.4% (4.7) | -2.3% (3.8) | +3.2% (5.0) | -0.3% (2.1) | +3.8% (6.2) | +1.3% (5.1) |
| Time through slow corners | -6.2% (6.8) | -2.9% (6.4) | -4.1% (5.5) | -0.4% (**7.0**) | -6.7% (7.7) | -3.2% (6.8) |
| Time through medium corners | -3.7% (5.5) | -2.0% (4.9) | +0.8% (2.7) | +2.6% (2.9) | -4.5% (7.1) | -2.4% (6.5) |
| Time through fast corners | +1.3% (5.1) | +3.1% (4.4) | -1.9% (4.9) | +1.2% (2.6) | -2.8% (5.7) | -0.6% (4.9) |
| Speed at the end of straights | +4.5 km/h (4.7) | +2.2 (3.4) | +4.2 (5.3) | +0.7 (4.7) | +5.3 (6.0) | +2.5 (4.8) |
| Speed along the lap, rms, km/h | 12.4 | 10.3 | 11.6 | 9.7 | 13.7 | 11.8 |

(The means over all 23 are from one report with the middle of the car on the line between walls too, before and after alike.) Over the 15 corners of the check circuits the mean size
of the speed error falls from 6.9 to 6.0%. The bias of slow corners there falls, the scatter does not: six corners, from -9 to +20%.

**Driven laps** (`tools/measure_driver.py`, alone, fresh tyres):

| | Monza | Budapest | Spielberg | Sakhir | Silverstone | Suzuka | Monaco | Jeddah | mean |
|---|---|---|---|---|---|---|---|---|---|
| Real, s | 78.79 | 74.89 | 63.97 | 89.17 | 84.89 | 86.98 | 69.95 | 87.29 | |
| Driven before, s | 78.86 | 73.35 | 64.86 | 84.75 | 84.20 | 85.57 | 66.92 | 85.60 | |
| ... against real | +0.1% | -2.1% | +1.4% | -5.0% | -0.8% | -1.6% | -4.3% | -1.9% | -1.8% (2.2) |
| Driven now, s | 80.05 | 74.83 | 65.78 | 85.92 | 85.30 | 87.20 | 68.86 | 86.80 | |
| ... against real | +1.6% | -0.1% | +2.8% | -3.6% | **+0.5%** | **+0.3%** | -1.6% | -0.6% | **-0.1% (1.4)** |
| ... against its ideal lap | +1.4% | +1.7% | +1.2% | +0.5% | +1.5% | +1.5% | -0.2% | +1.6% | +1.1% |

On 22 circuits (all but Shanghai, Las Vegas) the driven lap is -0.1% against the real one, mean size 1.5%, and 1.3% slower than the ideal; from -3.6% in Sakhir to +2.9% in
Zandvoort. In Austin the driver loses 3.2% (1.4% before): he cuts two slow corners too far inside at any speed, and practice makes him ever slower there. In Shanghai
our line crosses the inside of the last hairpin by 2.5 m, so with the ground beside the road simulated he leaves the road there, now as before.

**What else was tried** (fixed lines, tyre friction fitted again each time; cost of the misses on the fit circuits, then on the check circuits):

- Less friction alone: 47.2, 17.6. Laps get right, slow corners stay 8% too fast on the fit circuits.
- Less load sensitivity (5e-5, as TUMFTM) with the old downforce: 46.7, 19.4. Slow corners better, fast ones 5 to 7% too fast. With more downforce worse still.
- More downforce at the old sensitivity: the cost falls without end, 49.1 at 5.0 m2 to 43.2 at 8.0 (left-out cost 59.9 to 53.5), check 18.0 to 17.6. The adopted car: 43.5.
  So the data prefer the published downforce, but would not have found it alone.
- Friction as a power of the load (exponent -0.2, as the two published points give): fast corners 9% too fast. Not kept.
- **Room to the white line** instead of grip: 0.7 m on both sides asks for *more* friction than before (1.03) and leaves the laps 1.8 to 2.6% too fast: cost 48.0;
  1.0 m: 55.5. So it is not the width that drivers leave. It stays at 0 m.
- Traction from 0.82 to 1.0: the laps move by 0.9%, slow corners not at all. Driving out from 110 to 170 km/h fits at 0.92.
- Braking: timed stops of 14 drivers per circuit take 3 to 6% longer than ours between 320 and 120 km/h on the fit circuits (2 to 10% before), much alike at every speed. That says little about grip.
- Reference laps: all are the best laps of qualifying, light and on new soft tyres; like for like. The compound of the weekend was tested on 2026-12-22 and explains nothing.

**A clock in the data.** OpenF1's speed log runs 0.06 s behind its position log: driven and logged metres agree best at 0.04 to 0.08 s on 23 circuits, 14 drivers each
[M]. Real cars therefore seemed to brake 4 m later. `validate_traces.CLOCK_S` takes it out.

**Not solved.**
- Slow corners stay 9% too fast on average, most of all in Sakhir (+25%), Baku and Singapore; Spielberg and Spa are now too slow there. One number cannot do both. Roads were suspected; the check in "Slow corners in Sakhir" speaks against it.
- Symonds gives 0.3 s a lap for 10 points (0.15 m2) of downforce "on average". The old car had 0.29 s, this one 0.18 (11 circuits, 0.07 in Catalunya). Friction that falls in a straight line with load
  is only published up to 6000 N; a rear tyre now carries over 10,000 N at 300 km/h, and there the car gains almost nothing from more downforce. Above about 310 km/h its cornering limit even falls slightly. On the
  eight circuits looked at (fit, check, Spa, Lusail) it lifts nowhere where the real car is flat above 250 km/h, but for a kink in Lusail (14 km/h).
- The published 1% that a driver loses is ours, not a measurement of real drivers. With 0 or 2% the friction would move by about 2 to 3%.

**What depends on it.** Springs grow with the downforce, so the car rides as high as before (`sim/ride.py`) [E]. The gaps between the teams hold without a new fit: mean error 0.12% at the held-out
circuits (0.11 before). `f1-2026` takes over all of it: against the poles of 2026 -3.6% -> -2.1%, and what the new rules cost is -1.2% (fit) and -1.4% (others) off, before -1.8 and -1.4%. 10% less
downforce would bring it to -1%, but FIA's own figure is 30% less than in 2025, so it stays.

## Result of round 2 (grip replaced on 2026-12-23)

1. **The tyres had too much grip.** On the faster line the ideal lap of round 1 was 5.7% faster than the real laps of the fit
   circuits and 6.2% faster on the check circuits. With 13% less tyre grip that is 1.8% and 2.6%.
2. **The car's limits fit better now, the laps of our driver fit worse.** On the check circuits its lap goes from 1.1% too fast to
   2.6% too slow. The old car hid a slow driver behind too much grip.
3. **The size of the correction rests on an assumption**: how far a real driver is from the ideal lap (see "How the grip was found").
4. **One drag value cannot serve all circuits.** Monza needs 1.11 m2, Budapest 1.53 m2. This needs wings per circuit.

## Values

| Number | f1-2025 | Round 1 | Now | Confidence | Why |
|---|---|---|---|---|---|
| `mu_front`, `mu_rear` | 2.37, 2.58 | same | 2.06, 2.24 | high that it is lower, medium on the size | 0.87 of the old grip; corner times on the fit circuits ask for 0.87 to 0.88, and 0.84 to 0.91 when one circuit is left out |
| `brake_grip` | 0.95 | 0.665 | 0.774 | as in round 1 | the same braking force as before: 0.774 x 0.87 = 0.67 |
| `traction` | 0.60 | 0.66 | 0.85 | low to medium | driving out of corners, fit circuits only; see below |
| `power` | 555 kW | 625 kW | 625 kW | medium | found again from straights alone: 625 (fit), 616 (check), 615 kW (other) |
| `drag_area` | 0.99 m2 | 1.40 m2 | 1.40 m2 | medium as an average | median of the fit circuits 1.39; changing it helps Monza and hurts Budapest or the reverse |
| `drs_drag` | 0.84 | 0.78 | 0.78 | low to medium | 0.79 (fit), 0.84 (check), 0.76 (other) |
| `lift_area` | 5.6 m2 | 5.6 m2 | 5.6 m2 | low | cannot be told from tyre grip, see below |

Most grip in a corner, in g: 2.3 at 72 km/h (was 2.7), 3.7 at 180 (4.2), 4.9 at 252 (5.6), 5.8 at 306 (6.7).

## Before and after

Both on the fastest line of the car in question. Mean error, simulated against real; in brackets the mean size of the error. "Before" is
round 1. **Check circuits: Silverstone and Suzuka, never used to choose a value.** Fit: Monza, Budapest, Spielberg, Sakhir.
The last column says what happened to the size of the error on the check circuits.

| Ideal lap | Fit: before | now | Check: before | now | Check events | Check |
|---|---|---|---|---|---|---|
| Lap time | -5.7% | -1.8% | -6.2% | -2.6% | 2 | better |
| Mean speed along the lap | +3.6% | +0.5% | +4.1% | +1.2% | 2 | better |
| Speed along the lap, rms, km/h | 17.5 | 13.0 | 18.1 | 11.5 | 2 | better |
| Slowest speed, slow corners | +26.1% (26.1) | +11.0% (13.3) | +25.6% (25.6) | +10.4% (12.1) | 6 | better |
| Slowest speed, medium corners | +18.5% (18.5) | +4.6% (6.7) | +14.2% (14.2) | +0.7% (2.5) | 5 | better |
| Slowest speed, fast corners | +14.1% (14.1) | +1.3% (4.1) | +19.2% (19.2) | +5.1% (5.1) | 4 | better |
| Time through slow corners | -14.1% (14.1) | -6.6% (7.3) | -14.2% (14.2) | -5.2% (6.1) | 6 | better |
| Time through medium corners | -12.8% (12.8) | -3.0% (6.0) | -10.5% (10.5) | +1.3% (2.0) | 5 | better |
| Time through fast corners | -11.1% (11.1) | -0.5% (3.9) | -14.9% (14.9) | -3.8% (3.8) | 4 | better |
| Speed at the end of straights | +5.5 km/h (4.0%) | +2.4 (2.9%) | +4.0 km/h (3.1%) | +2.0 (2.5%) | 13 | better |
| Starts to brake later by | +5 m (8) | +3 m (7) | -3 m (15) | -10 m (10) | 11, 10 | smaller errors, but now all one way |
| Hardest braking | -5.6% (8.3) | -5.7% (8.1) | +8.6% (8.6) | +4.5% (4.5) | 2 | better |
| Braking 260-160 km/h, time | +6.3% (8.6) | -0.1% (7.3) | -3.5% (9.9) | -9.2% (9.2) | 4, 5 | bias **worse**, size about the same |
| Braking 160-100 km/h, time | +2.5% (20.3) | +4.6% (27.2) | -10.1% | **-19.9%** | 1 | **worse**, one stop |
| Driving out 90-140 km/h, time | +9.6% | +1.6% (13.0) | +25.8% | -8.1% | 1 | better, one exit |
| Driving out 120-160 km/h, time | +22.6% (27.7) | -0.9% (12.2) | +8.4% (8.4) | -5.8% (5.8) | 2 | better |
| Driving out 160-220 km/h, time | +0.7% (5.1) | **-3.5% (6.9)** | -0.9% (7.3) | -0.4% (6.9) | 4, 6 | about the same |

| Lap of our driver | Fit: before | now | Check: before | now | Check events | Check |
|---|---|---|---|---|---|---|
| Lap time | -0.2% (2.3) | **+3.5% (3.9)** | -1.1% (1.1) | **+2.6% (2.6)** | 2 | **worse** |
| Mean speed along the lap | -0.7% (1.7) | **-3.1% (3.2)** | -0.1% (1.0) | **-2.8% (2.8)** | 2 | **worse** |
| Speed along the lap, rms, km/h | 12.4 | **16.2** | 10.9 | **14.5** | 2 | **worse** |
| Slowest speed, slow corners | +10.9% (12.6) | -0.3% (10.6) | +13.9% (13.9) | +1.7% (6.9) | 6 | better |
| Slowest speed, medium corners | +4.8% (7.8) | **-7.2% (8.4)** | +2.3% (3.2) | **-9.1% (9.1)** | 5 | **worse** |
| Slowest speed, fast corners | +0.2% (6.1) | **-10.7% (11.1)** | +5.8% (5.8) | **-6.5% (6.5)** | 4 | **worse** |
| Time through slow corners | -4.4% (6.3) | +2.7% (**7.9**) | -6.6% (6.6) | +2.1% (5.0) | 6 | better |
| Time through medium corners | -2.8% (6.3) | **+7.3% (8.2)** | -0.7% (3.6) | **+10.7% (10.7)** | 5 | **worse** |
| Time through fast corners | +0.5% (5.8) | **+11.9% (12.0)** | -4.8% (4.8) | **+6.7% (6.7)** | 4 | **worse** |
| Speed at the end of straights | +0.4 km/h (2.3%) | -2.1 (2.1%) | -1.5 km/h (2.0%) | **-3.9 (2.2%)** | 13 | **worse** |
| Starts to brake later by | +4 m (7) | 0 m (9) | +2 m (18) | -14 m (14) | 11 | smaller errors, but now all one way |
| Hardest braking | -7.2% (9.3) | -8.1% (9.8) | +1.2% (1.3) | +0.7% (0.7) | 2 | better |
| Braking 260-160 km/h, time | +0.9% (8.2) | +2.1% (**13.0**) | -3.5% (9.0) | -2.7% (**13.8**) | 5, 4 | bias better, size **worse** |
| Driving out 90-140 km/h, time | +23.5% | +3.0% (3.9) | +15.1% | -7.7% (7.7) | 1, 2 | better |
| Driving out 120-160 km/h, time | +14.9% (18.0) | -2.5% (13.8) | +20.7% (20.7) | +1.2% (5.8) | 3, 4 | better |
| Driving out 160-220 km/h, time | +0.4% (6.3) | -0.1% (7.3) | +4.1% (6.7) | +2.3% (5.0) | 6 | better |

Placed between the two laps as explained below, the time through the corners of the check circuits goes from -8.6% to +0.5% (slow), from
-9.9% to +2.3% (medium) and from -12.0% to -0.1% (fast). These are the numbers the tyres were fitted to, on the other circuits.

### Which part is the car, which part the driver

A right car driven perfectly should be a little faster than a real lap. On the check circuits the car's own limits are 2.6% faster than
the real lap and our driver is 2.6% slower. So of the 5.2% between the two nothing speaks for a car that is too slow: **the 2.6% that a
viewer sees is the driver.** It plans with at most 98% of the grip and stays 1 m from the lines, and in medium and fast corners it
gives away 7 to 12% of the time. The ideal lap being 2.6% too fast may be a driver error every real lap has, or grip that is still too
high; these laps cannot tell.

| Circuit | Group | Real, s | Ideal before | now | Driver before | now |
|---|---|---|---|---|---|---|
| Monza | fit | 78.79 | 75.93 | 78.57 | 80.50 | 82.80 |
| Budapest | fit | 74.89 | 69.57 | 73.25 | 74.24 | 77.95 |
| Spielberg | fit | 63.97 | 61.68 | 64.18 | 65.30 | 67.50 |
| Sakhir | fit | 89.17 | 81.60 | 84.59 | 85.60 | 88.45 |
| Silverstone | check | 84.89 | 80.05 | 83.07 | 84.24 | 87.22 |
| Suzuka | check | 86.98 | 81.10 | 84.36 | 85.75 | 89.13 |
| Spa | other | 100.56 | 97.39 | 100.60 | 102.03 | 105.60 |
| Montreal | other | 70.90 | 67.82 | 70.02 | 72.30 | 74.39 |
| Austin | other | 92.33 | 85.84 | 89.09 | 90.69 | 94.87 |
| Melbourne | width estimated | 75.10 | 71.08 | 73.45 | 75.12 | 77.51 |
| Catalunya | width estimated | 71.38 | 66.20 | 69.01 | 70.12 | 73.35 |
| Yas Marina | width estimated | 82.21 | 76.92 | 79.94 | 81.31 | 84.40 |
| Monaco | width estimated | 69.95 | 61.48 | 64.26 | 67.96 | 70.90 |
| Singapore | width estimated | 89.16 | 78.38 | 82.00 | 84.14 | 87.69 |
| Jeddah | width estimated | 87.29 | 78.71 | 82.39 | 85.60 | 88.90 |
| Baku | width estimated | 100.20 | 90.76 | 93.85 | 96.55 | 99.54 |

Lap time was never fitted.

## Which ideal lap

Found 2026-12-22: `validate_corners --car f1-2025-calibrated` gave 82.74 s at Monza and 66.78 s at Spielberg, the table above 78.57 and 64.18.
Same car, same speed calculation. What differs, one step at a time, ideal lap in s:

| | Monza | Spielberg |
|---|---|---|
| `validate_corners` and `validate` before: line of least curvature, 0.7 m from the white lines, one set of wings | 82.74 | 66.78 |
| flap placed by metres along the road instead of by share of the lap | 82.79 | 66.83 |
| the line of least lap time (`track/fast_line.py`) instead of that of least curvature | 80.07 | 65.07 |
| the car's centre up to the white line instead of 0.7 m from it: `calibrate`, and the table above | 78.57 | 64.17 |
| the wings of the circuit (`car/wings.py`), which the car has in every race | **78.15** | **64.33** |
| Real | 78.79 | 63.97 |

So two thirds of the gap is the line, one third the margin, and the wings hardly matter for the lap (at Monza they take 0.4 s off, at Spielberg they add 0.2).
**The last row is the car's limit**, and `f1sim.realism` uses it, for three reasons:

- A limit is the best that can be done. The line of least curvature is not: with "f1-2025" its ideal lap at Spielberg is 64.73 s, and the trained driver fasttd3 drove
  that car round in 63.05 s.
- The grip of this car was fitted on the fastest line with 0 m. Judged on a slower line it looks 5% too slow, and more grip would be the wrong answer.
- The car that races has the wings of the circuit.

`validate_corners` and `validate` now do the same for the corrected car and give the same laps. `--line curvature` brings the old numbers back. For "f1-2025" nothing changed: it
was fitted on that line, and only there its numbers mean something. `calibrate` and `validate_car` still use one set of wings, because the fit did.

Not certain: the 0 m is an assumption [E] (see "Noise and method"), worth 1.5 s at Monza and 0.9 s at Spielberg. The search for the line ends up to 0.4 s apart from
different starts [M]. The air of the circuit is not in it: the report shows that lap beside it.

## How the grip of round 2 was found (its assumption proved wrong, see above)

- **Between two laps.** The ideal lap alone asks for about 0.83 of the old grip, our driver's lap alone for about 0.96. A real driver is
  somewhere between. Where, was taken from three trained drivers (fasttd3, apprentice, flashsac) with the car "f1-2025" at Spielberg:
  20% of the way to the ideal lap in slow corners, 88% in medium and 63% in fast ones. **One circuit, another car, simulated drivers: this
  is the weakest link.** Moving all three by 20 points moves the result between 0.85 and 0.90.
- **The size.** The first fit gave 0.874 from corner times and 0.853 from slowest speeds; 0.87 was taken. `calibrate --tyres`, run
  afterwards with the new traction, gives 0.884, and 0.903, 0.870, 0.855 and 0.906 without Monza, Budapest, Spielberg and Sakhir. The
  values were not moved again: the difference is smaller than that spread.
- **Tyres, not downforce.** If downforce were wrong, slow corners would ask for another correction than fast ones. Alone, slow corners ask
  for 0.91, medium for 0.84 and fast for 0.91. No mix of tyres and downforce gives that pattern. With both free, the downforce area jumps
  between 4.8 and 9.0 m2 when one circuit is left out, and the fit hardly improves. So only the tyres were changed.
- **Braking force was kept.** Round 1 measured it from timed stops. `brake_grip` went up by as much as the tyres went down.
- **Traction** was chosen on the fit circuits among 0.70, 0.774 (the force of round 1), 0.85 and 0.92. Driving out from 120 to 160 km/h is
  off by +3% (ideal) and -2% (driven) with 0.85, and by +10% and +6% with 0.774. It drives 12% harder than round 1. This disagrees with
  round 1, which saw so much force only in the top tenth of real samples at 130 to 150 km/h; the check circuits, with one to four exits,
  now drive out up to 8% too quickly. It was not lowered for that, because the check circuits are not for tuning.
  **Measured again with up to 14 cars per circuit** (`python -m f1sim.realism.stops`, 2026-12-23): 0.92 stays. Over 64 exits from
  120 to 160 km/h the median error is 0%. The mean is +5% because of a few exits far off: Suzuka 5,494 m, Singapore 3,637 m, Sao Paulo 2,548 m. From 160 to 220 km/h the car is 2% too quick (84 exits). More or less traction would move all exits alike and mend none of these.
  The one-lap figures that called Monaco 19% too slow rest on three samples each, so the report now gives them no verdict.

## Drag and downforce per circuit

What each circuit would need with the other values above. Drag comes from full throttle on straights, so no line is involved.

| Circuit | Drag area, m2 | Downforce area, m2 (16 to 84% range) |
|---|---|---|
| Monza | 1.11 | 4.8 (4.5-5.0) |
| Spa | 1.21 | 5.6 (5.4-5.7) |
| Silverstone | 1.25 | 5.5 (5.2-5.7) |
| Spielberg | 1.30 | 6.9 (6.8-7.1) |
| Montreal | 1.36 | 5.5 (4.8-6.7) |
| Austin | 1.43 | 5.5 (5.2-5.8) |
| Suzuka | 1.48 | 5.7 (5.6-6.0) |
| Sakhir | 1.50 | 4.4 (3.5-5.2) |
| Budapest | 1.53 | 5.9 (5.6-6.3) |

The order of drag is the order of wings one would expect. It includes wind and air density (Spielberg is high up). Downforce is weak
evidence: more at Spielberg than at Budapest and less at Sakhir than at Monza cannot be the wings, so errors of the road end up in it.
With one drag value the ends of straights are 11 km/h too slow at Monza and 9 to 10 km/h too fast at Budapest and Sakhir (ideal lap).
**Proposal, not built here:** a wing level per circuit, set from drag, with the downforce that `car/setup.py` gives for it.

## Why drivers beat the pole lap at Spielberg

From round 1, with the car "f1-2025"; "proposed" means the values of round 1.

| | fasttd3 | apprentice |
|---|---|---|
| Real pole lap | 63.97 s | 63.97 s |
| Driver, replayed | 63.05 s | 63.36 s |
| The car's limits on the driver's path, now | 62.52 s | 62.67 s |
| The same with the proposed values | 62.99 s | 63.09 s |

- **Mostly the car or the shape of the circuit, not the track edges.** The centre of fasttd3 is over a white line in 5% of the samples, by at
  most 0.39 m (apprentice 5%, 0.61 m). The rule allows 1.0 m, so neither uses it up. The rule is the real one: all four wheels over.
- Edges do matter in principle: 1 m more road on each side is worth 0.9 to 3.4% per lap on the circuits with measured widths, 1.6% at
  Spielberg. What the drivers would lose if their centre had to stay inside the lines was not measured.
- Only 0.17 s of the 0.92 s is won within 50 m of the corners' slowest points. The rest is won on the way in and out. fasttd3 stops harder
  than the real car in two of three matched stops.
- The proposed values make these paths 0.4 to 0.5 s slower. Trained drivers would probably still beat this pole lap, by less.
- What is left could be too much grip in fast corners or a wrong shape of the circuit: `data/tracks_v2/SOURCE.md` notes that the real lap
  leaves this road by up to 5 m near 3.8 km, and the recorded path is 2.3 m beyond the line in the median corner, more than
  the rules allow. That path is not the driver's own (see "Noise and method"), so it proves nothing about track limits. **Spielberg is a poor circuit to judge the car by.**

## Power unit (2026-12-20)

Only for the corrected car with `wearing=True`. `car.power` and everything worked out from it (ideal laps, lines, wings) is unchanged.

**What real laps show** [M]: 84 qualifying laps (14 drivers, fit and check circuits), drag free for every car, give 617 kW at the wheels
on the fit circuits and 626 kW on the check circuits, against 625 kW in the car. In the first 8 s of a straight the power stays within
about 3% of its mean. Before and after pit stops in races the same cars give 0.960 of their qualifying power on the fit
circuits (7 cars), 0.959 on the check circuits (4 cars) and 0.971 on 20 circuits (49 cars). Fuel in the race is an estimate.

**What was wrong**: the engine alone gave 554 kW at the wheels and the motor another 106, switched off at Monza after about 4 s of a
straight. And all energy of the MGU-H went through the battery, inside the 4 MJ a lap; the rules let it feed the motor directly,
outside that limit [R].

**Now**: engine 596 kW (was 630), from the assumption that the motor is on 95% of the time in qualifying [E]; MGU-H 54 kW (was 40),
chosen on the fit circuits among 48, 54, 60 and 75 so that a race lap has 0.96 of the qualifying power [F]. Together 716 kW at the
crank; Mercedes publishes "700+ kW" and 75 kW for the MGU-H [R].

The car as it races and trains (ERS mode "race"), kW at the wheels at full throttle. "Real" is the measured race power, scaled so that
the qualifying power of the same cars is the 625 kW of this car. One lap of the rule-based driver per circuit.

| | Fit: real | before | now | Check: real | before | now |
|---|---|---|---|---|---|---|
| Mean of the lap | 600 | 606 | 600 | 599 | 597 | **592** |
| 0 to 2 s after the throttle opened | 590 | 614 | 607 | 601 | 613 | 606 |
| 2 to 4 s | 614 | 618 | 612 | 596 | 600 | 598 |
| 4 to 6 s | 612 | 594 | 612 | 571 | 598 | 592 |
| 6 to 9 s | 594 | 568 | 579 | 582 | 576 | **590** |
| over 9 s | 574 | 554 | **548** | 536 | 554 | 524 |
| Mean size of the error of the five | | 19 | 12 | | 13 | 10 |

The check circuits rest on 4 cars, whose race power is uncertain by about 10 kW. So they show no measurable change, neither better
nor worse. The fit circuits are better, but two numbers were set with their help.

**Still wrong**: in this mode the motor is cut completely late on long straights, with the part that the MGU-H could give for nothing.
That leaves 525 kW there, less than before (554) and less than the real 536 to 574.

Tried and not kept: the MGU-H driving the motor everywhere, and the plan spending only what braking gives back, with 58 kW for the MGU-H
(chosen again on the fit circuits). Mean size of the error of the five rows: fit 12 to 9 kW, check **10 to 15 kW**. Over 9 s: fit 574 kW
against a real 574, check 573 against a real 536. It was taken back for the check circuits, but their real figure over 9 s is a single
sample of one car (37 samples on the fit circuits). Without that row both versions miss the check circuits by 9 kW.

Another check, not of the race mode: qualifying straights from the real speed at their start, with 4 MJ from the battery spent in the
best places and the MGU-H always feeding the motor.

| Error in km/h | Fit: before | now | Check: before | now |
|---|---|---|---|---|
| Speed along the straight, rms | 3.09 | 2.04 | 2.98 | 2.45 |
| Speed at the end, mean size | 3.65 | 2.82 | 3.32 | **3.67** |

The end got worse at Suzuka (2.9 to 3.7), better at Silverstone. A constant 625 kW shows the same error at Suzuka, so it may be the drag
there. Speeds cannot tell engine, motor and losses (`DRIVELINE`) apart, only their sum and its shape along a straight.

## Why the ideal lap was too fast in slow corners (2026-12-22)

One thing changed at a time on the old roads, everything else kept (ideal lap with the circuit's own wings, one start line, so the
base differs by up to 0.3% from the report). Slow = corners the real car takes below 150 km/h; "speed" is our slowest speed there against
the real one. Real laps [M], changes [E].

| Changed | Sakhir (measured widths) | MexicoCity (measured) | Baku (10 m all round) | Singapore (10 m all round) |
|---|---|---|---|---|
| nothing | -5.3%, speed +21.0% | -5.0%, +12.8% | -6.5%, +24.9% | -8.4%, +22.7% |
| line kept 1 m further inside | +1.16 s: -4.0%, +16.2% | +1.86 s: -2.6%, +6.4% | +2.70 s: -3.8%, +14.9% | +2.68 s: -5.4%, +12.1% |
| road centre from the map | +0.26 s: -5.0% | -0.08 s | +2.15 s: -4.3%, +17.3% | +2.61 s: -5.5%, +12.5% |
| all grip -5% | +1.66 s: -3.4% | +1.51 s: -3.0% | +1.66 s: -4.8% | +1.87 s: -6.3% |
| traction -10% | +0.40 s | +0.46 s | +0.34 s | +0.47 s |
| no height, no banking | -0.16 s | +0.09 s | -0.09 s | -0.06 s |
| drag of steering 10 times | +0.11 s | +0.71 s | +0.33 s | +0.49 s |
| tyre compound of that weekend | -4.5% | -5.3% | -6.8% | not run |
| air density of that place | -5.4% | -4.8% | -6.5% | not run |

Checked apart: slip angle and yaw inertia of a two-axle car on the same line cost 0.4% at Monza and 0.2% at Sakhir and change slow corners by
at most 1 km/h, so the point-mass ideal lap is not the cause. At Austin the measured edges agree with the mapped road surface to 1 to 2 m
(5 m at one outer edge), yet the lap is 3.8% too fast.

What follows:

- **Between walls** (Baku, Singapore, Monaco, Jeddah) the road was the error: the centre was up to 8 m off, and the line let the
  middle of the car run on the white line, half a car inside the wall. Both are repaired below, except Monaco's centre.
- **On measured roads** (Sakhir, MexicoCity, SaoPaulo, Austin) geometry is not the cause. The harder compound explains 0.8% at Sakhir and
  Suzuka and 0.6% at SaoPaulo. The rest is grip at low speed or room that drivers leave; a real lap alone cannot separate the
  two (1 m of room and 3.5% of grip do the same to the lap time). Neither was changed to fit.

### After the new edges (2026-12-22)

Edges come from maps, older surveys and published figures, never from lap times (`data/tracks_v2/SOURCE.md`, "Widths and edges"). Ideal lap
against the real one; "slow" is the mean error of our slowest speed in corners of the band "slow". Same report before and after
(`python -m f1sim.realism --quick`, centre of the car on the white line at most); the last column also keeps the whole car inside the walls
(`least_margin`, 1.0 m), as `validate_car` now does.

| Circuit | Lap before | Lap after | Slow before | Slow after | Lap, car inside the walls |
|---|---|---|---|---|---|
| Baku | -6.5% | -6.3% | +33.3% | +36.7% | **-3.5%**, slow +23.6% |
| Singapore | -8.5% | -6.4% | +24.6% | +21.4% | **-3.4%**, slow +11.3% |
| Monaco (road kept) | -8.7% | -8.7% | +22.9% | +22.9% | **-3.7%**, slow +12.0% |
| Jeddah | -5.4% | -6.1% | +11.9% | +10.5% | **-3.4%**, slow +7.3% |
| Melbourne | -2.2% | **-5.6%** | -1.3% | +8.1% | |
| Catalunya | -3.6% | -3.4% | +0.6% | -0.8% | |
| YasMarina | -2.6% | -2.1% | +7.5% | +11.2% | |
| Imola | -2.9% | -2.7% | +2.2% | +1.0% | |
| Lusail | -1.7% | -1.6% | +5.8% | +5.6% | |
| Zandvoort | -2.2% | -1.7% | +10.0% | +10.6% | |
| Miami | -3.7% | **-4.0%** | +20.8% | +19.5% | |
| Austin (heights only) | -3.8% | -3.6% | +6.1% | +4.7% | |

Roads not changed, lap and slow corners: Monza -0.8%, +11.4%; Silverstone -2.2%, +8.7%; Spa -0.2%, -2.2%; Suzuka -3.1%, +8.4%; Budapest -3.0%, +4.9%;
Spielberg +0.6%, -5.3%; Sakhir -5.5%, +25.4%; Montreal -1.3%, +7.0%; Shanghai -1.7%, +3.7%; MexicoCity -5.3%, +10.0%; SaoPaulo -4.7%, +9.0%.

- **The goal of 3% is not met** on Melbourne, Catalunya, Austin, Miami, Monaco, Singapore, Jeddah, Baku, Suzuka, Sakhir, MexicoCity and SaoPaulo.
- Melbourne passed before only because errors cancelled: with 11 m all round turn 1 was 21 km/h and turn 6 61 km/h too slow, other bends
  too fast. On the measured road (13 to 15 m there) nearly all of it is too fast, like Sakhir and MexicoCity.
- What is left is no longer the road alone: on the twelve roads measured from the start the lap is on average 2.6% too quick, slow corners most. Not tested:
  whether that is tyre grip at low speed, room that drivers leave, or both.
- To do elsewhere: compare each circuit with the compound of its weekend, and let the report use `least_margin`.

## What the data cannot decide

- **Drag, wing level and electric power fading on long straights**: all three lower the acceleration at high speed.
- **Grip, downforce and load sensitivity**: very different mixes (downforce area 5.6 to 9 m2) fit the corner speeds equally well.
  Published figures decide since 2026-12-23.
- **Brakes or driver**: a real driver who brakes below the limit looks like a weaker car. The same holds for traction.
- **Corners on the seven circuits with estimated widths.** Their slow corners are 12% too fast, most likely through the widths.
- **What is wrong in slow corners.** Roads redrawn from the laps of 14 drivers were tried in three ways on 12 or 13 circuits (the inner edge, both
  edges, and centreline plus edges with two margins). Sakhir improved, most others got worse or only moved the error to faster corners.
  None was kept. Measured road edges are needed, not more laps.

## Noise and method

- About 4 samples a second, gaps up to 1.3 s, speed in whole km/h, brake only on or off. Both laps go through the same measuring code at
  the same places, but the simulated one has no sensor noise, so the hardest braking is the least certain figure.
- **OpenF1's positions do not show the driver's line.** Found after both rounds, with the best laps of 14 drivers on each of the 16
  circuits: their points lie a median of 0.02 to 0.03 m from one common curve, far closer together than cars drive. The
  feed appears to place every car on one fixed line per circuit. Speed, pedals, gears and times differ per car and stay usable.
  Cornering forces, edge use and road widths cannot be read from these paths. This explains forces of up to 1.5 times the car's limit at Spielberg.
- What that changes here: the 0 m that the ideal line keeps from the car's centre to the white line is now an assumption, not a measurement.
  1 m of road is worth 0.9 to 3.4% of lap time (above), so part of the tyre grip found could be an error in this number.
  The grip is fitted to speeds and times, not to the paths. Fitted again with 0.7 and 1.0 m on 2026-12-23, the car got worse (above).
- One lap per circuit, different cars, drivers, years, wind, temperature and tyres. The check group is two laps and five hard stops.
- Some events cannot be matched after a change, so a few rows compare slightly different sets.
- Hills are taken out of the accelerations. Wind, altitude and air density are not: Spielberg's thin air makes its drag area look small.
- Stops and exits that can be matched change with the car, so before and after are not always the same events.
- The values of round 1 come from the fit circuits, but two choices were made after the other circuits had been looked at: a drag value per circuit
  with the median as the result, and traction 0.66. Round 2 chose nothing from them, but
  starts from those values. The check is therefore not fully blind.
- The replays used today's source. Its car file is the same as in the frozen copy the drivers were trained with; other simulator files differ.
  fasttd3, apprentice, PPO and FlashSAC repeated their recorded laps to within 0.05 s.

## Races with this car

**2026-12-23, 16 cars, 8 laps, seeds 1 to 3** (`tools/race_event_log.py`), hits between cars with the old -> new grip: Monza 3, 8, 0 -> 0, 1, 5; Spielberg 0, 0, 0 -> 0, 2, 1.
Nobody retired. Penalties in the six races 16 -> 22. With the same grip and the old asphalt factors it was one hit in all six: three seeds do not tell such numbers apart.

**Round 2.**
8 cars, 3 laps, tyre wear, all effects, race control, our drivers; today's line against the faster one at Spa and Spielberg, dry with
seeds 0 to 2 and in 8 mm/h of rain with seed 0, with and without the effects made for the corrected car. The faster line never had more
cars out: none in the 12 dry pairs, and in the rain 2 against 2 at Spa with the new effects and none otherwise. These races used
the values of round 2 on both circuits, not wings per circuit.

## Next steps

1. Slow corners, 9% too fast on average with a wide scatter: measured road edges at Baku and Melbourne come before any other change to the car (Miami has them now, and its lap got no better, see "Measured edges"). Sakhir's road was checked and is not the cause.
2. A friction law for loads above 6000 N, so that more downforce still helps at 300 km/h.
3. Find how close a real driver comes to the ideal lap from something better than simulated drivers on one circuit.
4. Judge pace on a circuit whose shape fits the real lap better than Spielberg's.

## Heat of the tyres (2026-12-28)

**The question.** On the race screen the tyre temperatures jumped. They were those of the tread surface. Does the simulated tread change too fast?

**What a real tread does.** W. J. West, "Optimal tyre management for a Formula One car" (University of Pretoria), figure 3.11, shows the tread temperatures measured
on a Formula 1 car over a lap of Catalunya [R]. Read off the figure and set against the simulated lap with the same speed profile, old and new model:

| | Real | Before | Now |
|---|---|---|---|
| Swing within the lap, single tyres | 56 to 90 C | 27 to 57 C | 33 to 51 C |
| Fastest rise | 16 to 42 C/s | 10 to 14 C/s | 17 to 21 C/s |
| Mean of the four treads | 102 C | 119 C | 94 C |
| Typical error, front left / front right / rear left / rear right | | 35 / 23 / 23 / 13 C | 18 / 9 / 13 / 15 C |
| Swing of the inside | not measured | 9 C | 3 to 6 C |

So the tread was not too fast but too slow, and too hot. The front left still peaks lower than the real one (115 against 158 C).

**What was missing.** All heat came in through the tread, so the inside could never be warmer than the average tread. In real tyres it is: flexing heats a
rolling tyre from inside. Now `flex_still` and `flex_air` do that, 1.2% of load times speed [E]. The heat capacities are those of the same source [R]; link and air cooling were
fitted to the measured tread [F]. The cooling came out like that of a flat plate (12.6 and 18.0 against 13 and 17), which nothing had asked for.
Second check, not used in the fit: along the straight of Baku the tread loses 28 C at the front left and 20 C at the front right; Pirelli recorded about 30 C [R, autosport.com].

**Limits.** One lap of one older and lighter car on other tyres. Nobody measured its inside: the source worked it out too. Only `car/compounds.py` has the new heat; `f1` and `f1-2025` are unchanged.

**What the screen shows.** The car panels show the inside now. The tread is on the telemetry pages (`tyre_temp_*`), next to the inside (`tyre_core_*`).

**Each axle has its own best temperature.** With one ideal of 94 C for both, full races were slower: the front ran below it, the rear above it. In the measured car the front treads
average 90 C and the rear ones 112 C, so the difference is real and the shared ideal was the error. `ideal_shift` moves the best grip to 87 C in front and 101 C at the rear, the averages of
23 circuits (86.6 and 100.2) [E]. Pirelli's width of the window (3% at 15 C from the ideal) stays. One car alone at 97% of the grip with race fuel, s per lap:

| | 0.2.17 | One ideal | Two |
|---|---|---|---|
| Spielberg | 70.7 | 71.6 | 70.8 |
| Zandvoort | 75.9 | 76.5 | 76.0 |
| Monza | 86.9 | 88.1 | 87.0 |
| Suzuka | 96.3 | 96.8 | 95.7 |

Silverstone and Melbourne stayed within 0.2 s of 0.2.17; the cool ones got faster, Montreal by 0.9 and Baku by 1.9 s. First laps: against laps 4 and 5 the second lap costs from -2.4 to +1.8 s on 11
circuits, -0.2 on average; real fields lost 0.8 [M, OpenF1], but in traffic. Zandvoort and Baku warm up slower than the real cars, a wider window made Sakhir and Suzuka worse.

**Wear on it.** The best temperature went from 101 to 94 C, the average over the circuits as before, and cold rubber starts to grain at the same kind of lap (`GRAIN_START_2025`).
The road factors and pit plans were fitted again:

| | Before | Now |
|---|---|---|
| Losses per lap of age, root mean square error of 42 tyres | 0.019 s | 0.017 s |
| ... in the range over all ways to measure | 36 | 39 |
| ... in the 95% range | 35 | 31 |
| Error on a circuit left out of the fit | 0.033 s | 0.032 s |
| Pace gaps in races in range, of 22 | 16 | 17 |
| Best plan has as many stops as most cars made, of 19 dry races | 12 | 11 (Jeddah now two for one, Lusail one for two, Zandvoort right) |

Several of the tyres that left the 95% range sit within 0.001 s of its edge. Neither column is clearly better, so this is a better account of heat, not of wear.

**Tried and left out.** Other steps of wear between compounds (exponent 1.3 and 1.6), half and twice the share of ageing, ageing that doubles every 15 or 35 C: none
came nearer to the 42 losses. Other grip steps between compounds put 24 of 32 gaps in range instead of 21, but only 21 on circuits left out of the fit. In races a C4 gains
too little on a C3 (0.01 to 0.08 s where 0.3 to 0.7 were measured in Jeddah, Monza, Singapore and Yas Marina).

**Practice gaps** are now judged on a new tyre that is warm, as after a slow lap out of the pits. From cold blankets the fresh rubber was gone before the tyre was warm.

## Tyre life (2026-12-22)

**No cliff in the data.** Within the stints of 21 dry races (OpenF1, fuel taken out), the loss per lap fell with age for 15 of 42 tyres, rose for
5 and did not change measurably for 22 (95%, whole stints drawn again) [M]. The simulated tyre behaves alike: heat takes most at first. So a `life` of 70
laps in `race/tyre_plans.py` ("never falls off faster than it always lost") is neither an error of the wear model nor of the conversion;
the straight line of the pit wall costs 0.15 s per race against the exact curve. Teams stop because of the steady loss, long before any cliff.
Drivers stop before a tyre is finished, so the data cannot show what comes after.

**Eight races were on disk but unused.** With the old factors only 4 of their 16 tyres fell in the 95% range. Now each circuit has its own:

| Loss per lap of age | before | after |
|---|---|---|
| the 25 tyres judged so far, in the 95% range | 19 | 21 |
| the same, over all ways to measure | 23 | 22 |
| all 42 tyres | 24 | 36 |
| stints shorter than the longest real one, same circuits | 2 | 2 (Jeddah C3 48 of 49, YasMarina C3 41 of 42) |
| ... circuits added | - | 1 (SaoPaulo C3 40 of 52) |

These are fits: each circuit has one free number. The only blind test is how compounds differ: fitted to the 12 old races, one step
softer loses 1.30 times as much in the 8 new ones, really 1.34 +- 0.17. A life counts to 2.5 s of loss [E]; SaoPaulo's real C3 lost more than that itself.

**With the car of 2026-12-23** the factors were fitted again: 35 of 42 tyres in the range, 38 over all ways to measure, 12 of 22 pace gaps (before: 36, 38, 12; new car
with the old factors: 32, 38, 11). The numbers below are from before.

**Nothing known beforehand predicts a circuit.** Error on a circuit left out of the fit, s per lap (same 42 tyres): one constant 0.033, abrasion class
0.034, sliding energy per lap 0.033, road temperature 0.036, lap length 0.034, start pressures 0.035. On the 13 circuits with a published abrasion
rating (1 to 5): constant 0.034, rating 0.036, without Sakhir 0.019 and 0.020. How strongly heat ages the rubber (doubling every 12 C to never) moves it only
between 0.031 and 0.037. So energy and temperature were not made the driver of wear. What is left are compounds that swap places between
races: Montreal's C5, Singapore's C3, and mediums that lose twice as much as hards in YasMarina and Shanghai. No law with one step for all can hold both.

**Strategy.** The best plan on the simulated tyres (circuit's pit loss, race distance) has as many stops as most cars really made in 14 of 20 races
[M, OpenF1 stints], 13 before. Mexico City and Sao Paulo became two-stop races, as they were; Miami became one too, which it was not. Wrong:
Budapest, Miami, Singapore, YasMarina (two for one, by 3 to 4 s), Imola (one for two), Montreal (safety car stops). The plans use the soft, real teams the
hard: in the race a softer tyre gained 0.22 s a step, ours 0.34 (22 gaps). See "What a softer tyre gains".

**What a softer tyre gains (2026-12-28).** Practice, judged on one lap, gives 0.2 to 0.7 s a step; races, from the third lap of a stint on, 0.22 [M, 22 gaps].
One grip for every age cannot hold both. So half of each step (`FRESH_SHARE`) now belongs to a new tyre only and fades within a lap or two (`fresh_grip`):

| | one grip | half of it fades | half the step, no fading |
|---|---|---|---|
| Race gaps in their 95% range, of 22 | 12 | 16 | 17 |
| ... mean squared miss, in units of the error of measurement | 13.4 | 4.9 | 3.8 |
| ... mean difference | +0.25 s | +0.03 s | -0.01 s |
| Practice gaps, mean miss (10) | 0.14 s | 0.21 s | 0.27 s |

The share was chosen on the race gaps. Left out one race at a time, half stays the best and the miss is 3.8 against 13.4, without fading. The two sets of
data pull against each other, and the fit pays for the races in practice. How fast it fades is an estimate [E]: a slower fade loses the races again.
Factors of seven circuits were fitted again: 36 of 42 losses in the range, as before. With one pit loss for all (21.5 s), the best plan has as many stops as
most cars made in 9 of 19 dry races, 8 before; Miami, Austin and Suzuka became one-stop races, as they were, Imola and Lusail wrongly too.

**Cold tyres after a stop (2026-12-28), nothing changed.** Sectors 2 and 3 of the out lap against laps 4 to 6 of the same stint, 16 dry races [M]:
real tyres lose about 0.1 s in sector 2 and nothing in sector 3, traffic included. The simulated ones lose more where the lap works them little
(Singapore 0.8, Mexico City 0.5, Shanghai 0.4 s in sector 2) and nothing at Catalunya, Suzuka and Jeddah. The idea that ours warm up too easily was wrong.

**Grip of the asphalt** (goal: explain the 5% at Sakhir, MexicoCity, SaoPaulo). Pirelli's rating of asphalt grip, 1 to 5 [R, second hand]: Sakhir 3
(pitpass.com/71965), MexicoCity 2, Austin 3 (coffeecornermotorsport.com), Budapest 3 (blog.f1livepulse.com), SaoPaulo, Monza, Spa, Shanghai 3, Silverstone 4
(github.com/MoYuSOwO/stintegy-evo/pull/98). Spa and SaoPaulo have the same rating and 0.2% and 4.7% of error. Left-out error of the ideal lap on these nine: constant 2.05%,
rating 2.05%, compound of the weekend 2.11%, both 2.09%. No help, so nothing was adopted. Ratings of Spielberg, Suzuka, Montreal and
Catalunya were not found as text.

## Rain tyres (2026-12-23)

Pirelli says that intermediates take over from slicks when laps are 110 to 112% of a dry one, and wets from intermediates at 118% [R]. The dry
grip of the two treaded tyres was fitted to that on `f1-2025`. The calibrated car holds less, so the same water costs it more time and both
changes came late. Ideal laps on eight circuits (Spielberg, Silverstone, Melbourne, Spa, Monza, Sao Paulo, Montreal, Suzuka):

| Grip of intermediate, wet (medium = 1) | Slick to intermediate | Intermediate to wet |
|---|---|---|
| 0.95, 0.90 (before) | 113.5% (111.3 to 115.7) | 120.1% |
| 0.98, 0.93 (now, `TREADED_GRIP`) | 111.1% (109.4 to 112.9) | about 118% |

- **Check with real races, few and rough [M]:** Melbourne 2025, laps on both tyres were equal at 109 to 110% of the best slick lap of the race;
  Silverstone 2025, teams changed at 110 to 111%. The best slick lap of a race is not a dry lap of the same fuel, so 1% either way means nothing.
- **Checked again (2026-12-28):** intermediates in the last laps before most cars changed, against the best slick lap: 1.09 in Melbourne, 1.11 in
  Silverstone; ours change at 1.11, so within 2%. Spa cannot be used: its tyres are logged wrongly and it dried within two laps. How wet a lap time
  gets at a depth of water cannot be checked, because no feed gives the depth.
- **Races:** 8 wet races with 16 cars each way (Melbourne, Silverstone). Running or finished at the end: 110 of 128 cars now, 107 before. No difference.
- **Not changed:** how much grip a depth of water takes (`sim/weather.py`), which real data here cannot give, and what the pit wall believes
  (`race/strategy.py`). Its table agrees within 0.5% for treaded tyres up to 1 mm and is up to 3% too kind to slicks on a wet road.

## Asphalt grip of each circuit (2026-12-28)

**Finding.** The errors of the slowest speeds are not spread evenly: a circuit whose slow corners are too fast has medium and fast ones that are too
fast too. Over 189 corners on 23 circuits the circuit explains more than chance (F = 1.9, p = 0.01; for the time through corners 2.2). The split halves of a
circuit's corners agree with r = 0.4. Between circuits that is 3.4% of speed, or about 6% of grip; between corners of one circuit 10% of speed remain.

**So each circuit gets one grip** (`car/asphalt.py`, `tools/fit_asphalt.py`), fitted to the slowest speeds, shrunk by those two spreads. The mean error of the
car stays, because it belongs to the car. Lap times were not used:

| Ideal laps, 23 circuits | One grip | Own grip |
|---|---|---|
| Mean error of the lap | -1.5% | -1.5% |
| Spread between circuits | 1.7% | 0.8% |
| Circuits beyond 3% | 6 | 1 (Zandvoort, -3.4%) |
| Figures of the realism report within their limit | 276 (before 0.2.11) | 290 |

**Driven laps**, one car alone on new tyres (`tools/measure_driver.py`), against the best real lap: mean -0.1%, mean size 0.8%, 22 of 23 circuits within 2%.
Monaco is 2.7% too fast. The car stays on the road and does not spin on any circuit.

**Tyres on it:** the wear factors were fitted again: 35 of 42 losses in the measured range (36 before), 16 of 22 gaps between compounds as before. With one pit loss for all
(21.5 s) the best plan has as many stops as most cars made in 12 of 19 dry races, 9 before.

**What this is not.**

- Not an explanation of single corners: hidden from the fit, a corner is met only 1% better (10.7 to 10.5%).
- Not proof that it is all asphalt. A number for a whole circuit also takes in rubber, the temperature of that day and a road that is drawn too wide.
  What is known fits in part: Shanghai's new surface comes out high, Mexico City and Miami low.
- **The 2026 car does not have it.** Its pole laps on seven circuits [R] are a test that no fit has seen. The error at Melbourne shrinks (-6.0 to -4.2%), but
  Spielberg (+0.1 to -3.3%) and Spa (-0.7 to -2.8%) get worse; without Melbourne the spread stays the same (0.9%). So the values hold for the 2025 car.

**Melbourne's turn 13** is drawn too gently: the road was moved by up to 13 m after OpenF1's snapped line. With the corner of the older, surveyed layout the
slowest speed falls from 157 to 144 km/h (120 without the published widening; real 124), and the lap time does not move. The present corner stays until a photo shows it.

## Slipstream (2026-12-23)

No public figure says how much drag a modern car saves behind another, so `race/wake.py` had estimates that ended at 150 m. Speeds at the timing
points of 70 races of 2023 to 2025 (data: OpenF1) decide it. Every lap gives the speed at a point and the gap to the car that passed it before.
Compared with the same driver's laps with more than 5 s of free road in the same race, corrected for the fuel that is burned:

| Fast points (over 280 km/h), gap in s | 0.8 to 1 | 1.2 to 1.5 | 1.5 to 2 | 2 to 2.5 | 2.5 to 3 | 3 to 4 | 4 to 6 |
|---|---|---|---|---|---|---|---|
| Car ahead, median gain in km/h | with DRS | 2.1 | 1.9 | 1.4 | 1.3 | 0.9 | 0.3 |
| Control: free road ahead, a car that close behind | -0.5 | -0.7 | -0.4 | -0.2 | -0.2 | 0.0 | 0.0 |

- **It is the air, not the effort [M]:** a driver who is chased but has free road ahead gains nothing.
- **DRS is kept out:** gaps below 1.2 s count only at six points where the flap is shut (Monza, Suzuka, Yas Marina, Lusail, Budapest, Jeddah).
- **Fit [F]:** the drag loss is 0.15 x (1 + gap / 20 m)^-0.9. Ideal laps of the calibrated car behind another, at 14 points, mean km/h:

| Gap, s | 0.45 | 0.9 | 1.35 | 2.25 | 3.5 |
|---|---|---|---|---|---|
| Real | 1.5 | 2.2 | 2.3 | 1.2 | 0.9 |
| New | 2.7 | 2.2 | 1.9 | 1.3 | 0.9 |

  The old wake gave about 0.4 at 1.35 s and nothing from 2 s on, but around 5 at 0.45 s at most points.
- **What stays open:** strength and power trade off (0.13 with 0.8 and 0.17 with 0.95 fit as well). Wind and cars that drive beside the wake are in the
  real medians, while the fit has the cars in line in still air, so the pure tow is a little stronger. Below 0.6 s only few points say
  anything. Gains above 1 s behind may include battery that the attacker saved. For the 2026 car it is an estimate: it has not been measured.
- **Closer than 0.6 s, looked at again (2026-12-28), nothing changed.** All 11 timing points above 270 km/h with the flap shut, 25 races, whole races drawn again for the 95% range [M]: 3.3 km/h (0.6 to 5.1) at
  0.1 to 0.3 s, 1.8 (0.8 to 3.2) at 0.3 to 0.45 s, 1.5 (0.4 to 2.7) at 0.45 to 0.6 s, 1.6 (0.6 to 2.5) at 0.6 to 0.8 s. Our 2.7 at 0.45 s is inside, and many cars that close have already pulled out of the wake.
- **Dirty air:** cars that follow are slower through slow points too (2 km/h at 1 s, 1 at 2.5 s), but a car stuck behind a slower one looks the
  same, so this was not used. The published losses at 10 m and 20 m stay; further back the loss equals that of the drag [P].

## How closely cars follow: not the air (2026-12-28)

Laps 3 to 14 without safety car, share of the gaps at the line that are below 1 s [M, OpenF1]: 45% in 61 dry races of 2023 to 2025 (13% spread between
races). Twelve simulated races of 16 cars over the full distance, one seed each: 30%, against 43% in the real races of the same circuits (difference 13 +- 7 points).
The simulated cars queue 1 to 2 s apart, above all in Budapest, Singapore and Zandvoort (0 to 7%).

- **Dirty air does not cause it.** With no loss of downforce behind other cars at all, the gaps in Budapest and Zandvoort stay the same: below 1 s 4 and 13 of 90 with it, 2 and 9
  without. So the published losses stay, and the car is not changed.
- What remains is the driver: how close it dares to follow and how its pace differs from that of the car ahead. That belongs to 0.3.x.
- A short race is no test: 15 laps force a pit stop that spreads the field.

## Measured edges of Miami and Zandvoort (2026-12-28)

The painted lines on aerial photos replace one mapped width all round (`data/tracks_v2/SOURCE.md`). Both roads are wider than was assumed.

| Circuit | Ideal lap before | Now |
|---|---|---|
| Miami | -2.3% | **-3.6%** |
| Zandvoort | +0.9% | **-1.6%** |

- **The car is judged worse, and that is the honest result.** Of 52 figures of the realism report at the two circuits 9 got better and 34 worse. A
  road that was too narrow had hidden part of the car's speed. Miami now misses the goal of 3%.
- So the width of the road does not explain why slow corners are too fast: with the right width the error grows. The cause has to be sought in the car
  or in the path it takes.
- Asphalt factors of tyre wear and pit plans were fitted again: Zandvoort 0.74 (0.86 before), Miami 1.19 (1.17). The loss per lap of age stays in the
  measured range for all five tyres. At Zandvoort the medium is 0.46 s faster than the hard at age 3, real races 0.19 (-0.05 to 0.35).

## Banking of Zandvoort, and what it does to tyres (2026-12-28)

The survey (`data/tracks_v2/SOURCE.md`) finds banking of 3 to 7 degrees in bends that had none. The ideal lap gets 1.3 s quicker: 66.3 s, **-3.4%**
(-1.6% before). The report calls that worse. It is the same finding as with the road edges: on a road whose edges, height and banking are all
measured, the car is too fast. The slowest speed is 12% too high in slow corners and 6% in fast ones.

**A fault that this showed.** The stint model behind tyre wear and pit plans (`sim/tyre_laps.py`) charged the tyres with the whole cornering force,
also where the road carries part of it. In a bend of 15 degrees that is about 2.5 m/s^2 too much, and the front tyres of Zandvoort came out at 138 C. Now the road's
share is taken off and its push added to the load. Flat circuits are unchanged. Asphalt factors, fitted again: Zandvoort 0.74, Yas Marina 1.41 (1.30), Jeddah 1.32 (1.22).

| Zandvoort 2025, s per lap of age | Real (95% range) | Now |
|---|---|---|
| C4 | 0.063 (0.050 to 0.078) | 0.063 |
| C3 | 0.059 (0.047 to 0.070) | 0.062 |
| C2 | 0.039 (0.033 to 0.052) | 0.036 |

Both pace gaps between its tyres are in the measured range now (one of two before).

**Austin and Miami stay without banking.** Miami has at most 0.9 degrees beyond that of any road. In Austin (up to 3.1) the calibrated car copes: driven lap
92.0 s, real 92.3. But the driver of `f1-2025` spins in turn 1, and results with that car have to stay as they are.
