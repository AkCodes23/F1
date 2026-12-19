# Calibration of the car "f1-2025" against real laps

Measured 2026-12-20. The car "f1-2025" was left as it is. The proposal is in the simulator as the car "f1-2025-calibrated".

    python -m f1sim.validate_car                 the car as it is      (add --proposed for the new values)
    python -m f1sim.validate_car --edges         lap time against how much road may be used
    python -m f1sim.validate_car --fit           the fit behind the values
    python -m f1sim.validate_car Spielberg --model runs/realistic_car_fasttd3/best.zip

The figures here are fitted to OpenF1 laps. The raw laps are not in this repository; fetch them for your own use with
`tools/fetch_real_laps.py`.

## Result

1. **Braking is too strong, the clearest fault.** 260 to 160 km/h takes 0.75 s; the real cars needed 0.86 s (fit circuits).
   It shows on every group of circuits, on straight-line samples alone, and on the paths of all four trained drivers replayed.
2. **Power and drag both look too low.** They nearly cancel, which hid it. The old fit pooled Monza, which has the smallest
   wings and many of the high-speed samples, with the others under one drag value.
3. **Driving out of slow corners looks too slow**, so traction is probably too low. Part of that gap comes from our racing line.
4. **Grip cannot be judged from the ideal lap.** It is 9 to 17% too slow in fast corners, but mainly because of our line.
5. **The proposal takes back about half of the 0.9 s by which the best driver beats the Spielberg pole lap.**

## Proposed values

| Number | Now | Proposed | Confidence | Why |
|---|---|---|---|---|
| `power` | 555 kW | 625 kW | medium | separate fits agree: 625 (fit), 616 (check), 615 (other), 636 kW (estimated widths), if power is the same at all speeds |
| `drag_area` | 0.99 m2 | 1.40 m2 | medium as an average | median of the fit circuits. Really a wing setting: 1.10 Monza, 1.17 Silverstone, 1.42 Suzuka, 1.52 Budapest |
| `drs_drag` | 0.84 | 0.78 | low to medium | check circuits alone give 0.84, "other" 0.76 |
| share of grip used in braking (new) | 0.95 (`COMBINED_CAP`) | 0.70 | high that it is lower, medium on the size | 0.68 to 0.75 for other lines; check circuits 0.62, other 0.66 |
| `traction` | 0.60 | 0.66 | low to medium | see below; 0.60 to 0.72 is possible |

- Power and drag must change together. One without the other makes the car worse.
- The braking share is `DynamicCar.brake_grip`, felt by the physics and the planning alike. `TrialCar.brake_share` 0.70 counts on top of the
  0.95 of `COMBINED_CAP`, so it equals `brake_grip` 0.665 (mean difference 0.01% between 90 and 310 km/h, 5% at worst).
- Lowering only `brake_force` (to 30 kN) mends 260-160 km/h but not 160-100 km/h, and makes the hardest braking 18% too weak.
  `brake_force` stays at 40 kN: the laps allow about 38 to 48 kN.
- Grip, downforce and everything else: no change proposed.

**Traction.** The automatic fit gives 0.72 (0.70 to 0.75 for other lines), but it times the exits on our racing line, which is a poor one.
On the paths of the trained drivers at Spielberg, 90 to 140 km/h takes 1.25 s now, 1.15 to 1.17 s with 0.66 and 1.05 to 1.08 s with 0.72;
the real car took 1.19 s. That is one exit. The acceleration of the real cars without any line (under 1 g of cornering) puts 0.66 near the
upper quarter of the samples at 110 to 130 km/h and 0.72 near the top tenth at 130 to 150 km/h. So 0.66 was set by hand, after seeing both.

## Before and after

Mean difference, simulated minus real, with the line 0.0 m from the white lines. Circuits used for fitting: Monza, Budapest, Spielberg,
Sakhir. Check: Silverstone, Suzuka. Other: Spa, Montreal, Austin. One real lap per circuit, so 4, 2 and 3 laps.

| Quantity | Fit: before | after | Check: before | after | Other: before | after | Events (fit/check/other) |
|---|---|---|---|---|---|---|---|
| Lap time | -2.5% | -1.6% | -2.8% | -1.5% | -1.9% | -0.8% | 4/2/3 |
| Speed along the lap, rms, km/h | 11.1 | **12.7** | 13.6 | 12.0 | 11.1 | **12.1** | 4/2/3 |
| Mean speed along the lap | +0.8% | -0.3% | +1.7% | -0.1% | +0.8% | -0.6% | 4/2/3 |
| Top speed, DRS open, km/h | +6.4 | -1.3 | +12.3 | +4.8 | +4.9 | -4.5 | 4/2/3 |
| Top speed, DRS closed, km/h | +7.2 | -4.1 | +15.2 | +6.3 | +8.2 | +0.1 | 4/2/3 |
| Top speed, mean size of the error, km/h | 8.6 | 8.7 | 12.4 | 4.8 | 5.0 | **5.3** | 4/2/3 |
| Braking 260-160 km/h, time | -12.5% | +1.1% | -22.0% | -9.3% | -14.2% | -0.4% | 13/5/11 |
| Braking 260-160 km/h, distance | -13.3% | 0.0% | -23.0% | -10.0% | -15.1% | -1.1% | 13/5/11 |
| Braking 160-100 km/h, time | -16.1% | -3.4% | -18.5% | -6.8% | -22.4% | -15.4% | 6/1/7 |
| Hardest braking | +4.9% | -4.9% | +20.5% | +5.6% | +5.3% | +0.4% | 4/2/3 |
| Driving out 90-140 km/h, time | +26.3% | +18.6% | +18.9% | +11.5% | +20.1% | +13.8% | 4/1/7 |
| Driving out 120-160 km/h, time | +4.2% | +1.2% | +11.4% | +5.7% | +25.2% | +17.9% | 10/4/10 (fit after: 8) |
| Driving out 160-220 km/h, time | +1.5% | **-4.6%** | +2.7% | **-3.2%** | -2.5% | **-8.0%** | 15/6/12 |
| Slowest speed, slow corners (under 120 km/h) | +4.2% | +4.1% | +3.8% | +3.8% | +0.4% | +0.4% | 10/6/11 |
| Slowest speed, medium (120-200) | -4.0% | -4.0% | -5.8% | -5.9% | -6.1% | -6.2% | 13/5/8 |
| Slowest speed, fast (200-300) | -11.2% | -11.2% | -16.7% | -16.7% | -9.1% | -9.2% | 9/4/5 |

Bold: worse than before. The standard error is about 3 to 4% of the value for 260-160 km/h and 10% or more for 160-100 km/h;
`validate_car` prints it for every number.

Full throttle on straights, size of the error in m/s2 at the real samples (median per lap, then mean over laps): fit 0.67 to **0.78**,
check 0.85 to 0.61, other 0.56 to **0.67**. So the circuits kept out of the fit are split: one group better, one worse. The cause is
that one drag value cannot serve all wings. Monza shows it most: its ideal lap goes from 0.992 to 1.009 of the real one, with a top speed
16 km/h too low; Spa loses 12 km/h. `car/setup.py` would give the new car about 1.06 m2 with the smallest wings, close to the 1.10 m2 measured at Monza.

| Flat road | Now | Proposed | Range used in tests/test_dynamic_car.py |
|---|---|---|---|
| 0-100 km/h | 2.90 s | 2.61 s | 2.0-3.1 s, about 2.6 s usually quoted |
| 0-200 km/h | 5.31 s | 4.84 s | 4.0-5.8 s |
| 300-0 km/h | 2.41 s, 83 m | 3.23 s, 104 m | 60-130 m |

Those ranges are the project's own "commonly quoted" figures; no published source for them is on this computer.

| Circuit | Group | Real lap, s | Ideal/real now | Proposed |
|---|---|---|---|---|
| Monza | fit | 78.79 | 0.992 | 1.009 |
| Budapest | fit | 74.89 | 0.970 | 0.975 |
| Spielberg | fit | 63.97 | 1.001 | 1.006 |
| Sakhir | fit | 89.17 | 0.944 | 0.952 |
| Silverstone | check | 84.89 | 0.979 | 0.993 |
| Suzuka | check | 86.98 | 0.965 | 0.977 |
| Spa | other | 100.56 | 0.988 | 1.007 |
| Montreal | other | 70.90 | 0.992 | 0.999 |
| Austin | other | 92.33 | 0.965 | 0.970 |
| Melbourne | width estimated | 75.10 | 0.977 | 0.991 |
| Catalunya | width estimated | 71.38 | 0.961 | 0.971 |
| Yas Marina | width estimated | 82.21 | 0.966 | 0.975 |
| Monaco | width estimated | 69.95 | 0.920 | 0.925 |
| Singapore | width estimated | 89.16 | 0.921 | 0.926 |
| Jeddah | width estimated | 87.29 | 0.956 | 0.967 |
| Baku | width estimated | 100.20 | 0.927 | 0.939 |

Lap time was never fitted. Two errors pull it in opposite directions: an ideal lap has no driver error and no delay between braking,
turning and driving out, which makes it too fast; our line makes it too slow. A ratio near 1 is therefore no proof of a right car.

## Why grip is left alone

A fit to the slowest corner speeds asked for 9 to 13% more grip between 216 and 288 km/h. It was rejected. The slowest speeds
in the four fast corners of Spielberg, in km/h:

| Lap | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Real | 207 | 233 | 260 | 201 |
| Ideal lap on our line | 176 | 198 | 233 | 171 |
| Ideal lap on the path fasttd3 drove, same car | 212 | 260 | 276 | 188 |
| fasttd3 | 215 | 251 | 276 | 206 |

With today's grip the car is faster than the real one in three of the four, once it is on a better path. The line with the least
curvature is not the fastest: at Spielberg it costs 1.5 s (2.3%) against that path, where `track/line.py` assumes about 1%. That path goes
up to 0.39 m over the white lines, which explains at most 0.5 s of it. One circuit only: no driver was trained with this car elsewhere.

Slow corners point the other way: 4% too fast on the fit and check circuits. The likely cause is again the line. On the path of fasttd3
the same car is slower than the real one in both slow corners of Spielberg (66 against 74 km/h, 107 against 112).

## Why drivers beat the pole lap at Spielberg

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
  leaves this road by up to 5 m near 3.8 km, and the real car's centre seems to be 2.3 m beyond the line in the median corner, more than
  the rules allow. **Spielberg is a poor circuit to judge the car by.**

## What the data cannot decide

- **Drag, wing level and electric power fading on long straights**: all three lower the acceleration at high speed.
- **Grip, downforce and load sensitivity**: very different mixes (downforce area 5.6 to 9 m2) fit the corner speeds equally well.
- **Brakes or driver**: a real driver who brakes below the limit looks like a weaker car. The same holds for traction.
- **Corners on the seven circuits with estimated widths.** Their slow corners are 12% too fast, most likely through the widths.

## Noise and method

- About 4 samples a second, gaps up to 1.3 s, speed in whole km/h, brake only on or off. Both laps go through the same measuring code at
  the same places, but the simulated one has no sensor noise, so the hardest braking is the least certain figure.
- Positions are about 2 m off along the road, so cornering forces from the real path read too high (up to 1.5 times the car's limit at Spielberg).
- One lap per circuit, different cars, drivers, years, wind, temperature and tyres. The check group is two laps and five hard stops.
- Some events cannot be matched after a change, so a few rows compare slightly different sets.
- Hills are taken out of the accelerations. Wind, altitude and air density are not: Spielberg's thin air makes its drag area look small.
- The values come from the fit circuits, but two choices were made after the other circuits had been looked at: a drag value per circuit
  with the median as the result, and traction 0.66. The check is therefore not fully blind.
- The replays used today's source. Its car file is the same as in the frozen copy the drivers were trained with; other simulator files differ.
  fasttd3, apprentice, PPO and FlashSAC repeated their recorded laps to within 0.05 s.

## Next steps

1. Find a faster line than the one with the least curvature, or use a trained driver's path. Without that neither grip nor lap time can be judged.
2. Add the braking share to the car, then change power, drag, flap and traction together. Old drivers and results belong to the old car:
   give the new one its own name.
3. Set wings per circuit, at least for Monza and Spa.
4. Judge pace on a circuit whose shape fits the real lap better than Spielberg's.
