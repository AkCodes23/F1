# Known limits of the frozen car

The car `f1-2025-calibrated` stays as it is from 0.2.22 on, so that every driver trains on the same car. This page lists where it, its circuits and its races still differ from
real ones. Marks: [M] measured here against real data, [E] estimate. `python -m f1sim.realism` prints every single figure.

## Car

| Limit | Size | What is known |
|---|---|---|
| Slow corners | 4 to 7% too fast at the slowest place, then 1 to 3% too slow [M] | Real cars turn about 15 m earlier and drive out almost straight, the ideal line turns evenly. Less traction while turning did not cure it ([CALIBRATION.md](CALIBRATION.md)). |
| Ideal lap at Zandvoort | 3.4% too fast [M] | Edges, heights and banking there are measured, so the cause is the car or its line. It is the only circuit beyond 3%. |
| Driven lap in Monaco | 2.7% too fast [M] | Road widths there are one published figure. |
| Grip number per circuit | one factor each | Fitted to corner speeds. It stands for all that a circuit has in common and explains nothing. |
| C4 against C3 in races | 0.01 to 0.08 s, real 0.3 to 0.7 s [M] | Seen in Jeddah, Monza, Singapore and Yas Marina. Half of a softer tyre's step fades with wear, a compromise between practice and races. |
| Tyre warm-up at Zandvoort and Baku | second lap costs 1.8 and 1.2 s, real 0.4 to 1.0 s [M] | Other circuits are in range. |
| Best tyre plan | right on 11 of 19 dry circuits [M] | Imola and Lusail become one-stop races, though most real cars stopped twice. |
| Braking, 160 to 100 km/h | single stops 18% off either way, 5% too short on average [M] | Limit 10%. The fastest laps of one or two drivers are the comparison, so part of it is them. |
| Power at the end of long straights | 589 kW, real 572 kW [M] | Worked out from speed and drag, so good to about 10 kW. Top speeds agree within 1 km/h on average. |
| Differential and engine braking | fixed, no wheel speeds of their own | Real drivers adjust both. No public data to check them. |
| Damage | breaking speeds [E] | Nobody publishes them. All barriers give way alike, and there is no debris. |
| Left and right tyres | wear as one per axle | |
| `f1-2026` | [E] in large part | No grip number per circuit, and its slipstream has not been measured. |

## Circuits

- Silverstone's banking is missing: its survey could not be downloaded. Austin's is known but unused.
- Road widths of Monaco, and corner widths of Jeddah, Imola and Lusail, are single figures, not measurements along the lap.
- DRS zones and detection lines are those of 2025, detection lines good to about 50 m. The second line of Catalunya is read off a drawing [E].
- Pit lanes come from OpenStreetMap; speed-limit lines and boxes are 40 to 60 m off in the median. Melbourne and Monaco have an approximate lane.

## Rule-based drivers

These are faults of the driving, not of the car. They belong to 0.3.x.

- **Too few overtakes.** On the road 1.1 changes of place per 100 car-laps since 0.3.0 (median of 20 races, 0.25 in the same races before), in real races 2.8 (median of 70) [M].
- **Too much room.** In 0.2.23, 30% of laps are driven within 1 s of the car ahead, in real races 43% [M]. Dirty air is not the cause, nor is the gain in speed behind another car: 12 to 28 km/h on four circuits, in real races 14 to 27 [M].
- **Miami, pit exit.** A car that leaves the pits meets one that comes across the road from the far side. Since 0.3.0 drivers see such a car earlier; in one full race no car went out there, which proves little.
- **Suzuka, 130R, probably worse since 0.3.0.** Cars run a metre or two wide near 5,150 m: 18 and 24 track limit warnings and penalties in two races (seeds 3 and 5), 0 and 19 in the same races of 0.2.23 [M]. A short brake there makes the steering jump.
- **Monza, first chicane.** Two cars that arrive side by side touch at its apex more often than before the grip numbers.
- **Zandvoort, first lap.** Cars spin near 2,200 m.
- **Monaco, after a touch.** Two cars that touch can hold up the cars behind until they stand, which brings out a safety car.
- **Lapped cars.** A leader loses 0.35 to 0.65 s for each car it laps (three races) [M].
- **Spins alone.** Rarer than before, not gone. A car that changes its path as a bend begins can run wide and spin, and a puncture at speed just before a corner can end in a spin or off the road: 6 cars out in 96 tries on four circuits with 0.3.0 [M].
- **Yas Marina, first lap.** A car can run into the one ahead while braking for the corner near 2,650 m.
- **Stops in Jeddah.** Since 0.2.23 traffic puts off a stop by five laps at most, an estimate. No car stays out on worn-out tyres any more, but the median car finished 28 to 51 s later in all three races there [M].

## Full races

0.3.0 was driven over 20 of these races and seed 5, see the [changelog](../CHANGELOG.md). The figures below are of 0.2.23.

69 races of 0.2.23, 23 circuits with seeds 1 to 3: 1,049 of 1,104 cars finished, 95.0% [M]. By seed 93.2%, 92.1% and 99.7%; the aim was 92% with each, which the second reached by one car.
0.2.22 had 1,048, so the two versions do not differ by more than chance. 45 of the 55 cars that went out were the one that breaks down in nearly every race of its seed.
The other 10 spun, had a puncture or were hit: 7 of them with seed 2.
