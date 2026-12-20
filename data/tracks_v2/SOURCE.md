# Track data, version 2

Twenty-four circuits in their current layouts. Built by `tools/build_tracks.py`, fetched and built 2026-12-19; eight were added
on 2026-12-20 and have their own section below. The sections before it describe the first sixteen.
`data/tracks` holds the older data and is unchanged.

Columns: x_m, y_m, w_tr_right_m, w_tr_left_m, z_m, banking_deg.
Driving direction, first row at the start line. z is the height above the start line.
Banking is positive where the left edge is higher, so a banked left-hand bend is negative.

## Sources and licences

| Data | Source | Licence |
|---|---|---|
| Road and widths of Monza, Silverstone, Spa, Suzuka, Budapest, Spielberg, Sakhir, Montreal, Austin | TUMFTM racetrack-database, unchanged, see `data/tracks/SOURCE.md` | LGPL-3.0, text in `data/tracks/LICENSE` |
| Road of Yas Marina, Melbourne, Catalunya, Monaco, Singapore, Jeddah, Baku | github.com/bacinger/f1-circuits, commit fda4a2f74728fa033c81ba8d3b628966a4a095d2, corrected as described below | MIT, notice below |
| Start line of Yas Marina, Melbourne, Catalunya | transferred from the older TUMFTM layout | LGPL-3.0 |
| Height, DRS zones, corrections of road and widths, start line of the four new circuits | fastest qualifying lap of 2023-2025, OpenF1 (openf1.org), `tools/fetch_real_laps.py` | **open question**: that script keeps the laps for use on this computer, "not for redistribution". The files here contain values derived from them. Settle this before publishing the folder. |
| Widths of the seven rebuilt circuits | "Reference width" in the FIA list of licensed circuits, 2025-10-02 (fia.com/sites/default/files/circuits_fia20251002.pdf) | single facts |

The f1-circuits author names a Google My Maps drawing as the initial source. The MIT licence is the author's own statement.
OpenStreetMap was used only to check: the f1-circuits lines of Jeddah and Yas Marina lie within a median of 1.0 m and
0.9 m of it (95 %: 2.5 m and 1.8 m). No OpenStreetMap data is in these files.

## Measured

- Road and widths of the nine unchanged circuits (TUMFTM: GPS and satellite images).
- Height: recorded along the real lap about 4 times a second, smoothed over 15 m (one standard deviation). Short
  crests are slightly flattened. Left out: two samples on Suzuka's bridge with a
  false dip of 3 to 4 m. The steepest gradients are limited by the sampling: Spa reads 14 % (15 % unsmoothed), 18 % is often quoted.
- Total height differences agree with formula1.com ("Highs and lows") to about 1 m. It lists no figure for Jeddah.

- The laps are laid on each road with one scale factor (0.994 to 1.002): their size is up to 0.6 % off.

## Corrected with the real lap (seven rebuilt circuits)

**Weaker than it reads.** OpenF1 appears to place all cars of a circuit on one fixed line (14 drivers within 0.02 to 0.03 m, median; see
`docs/CALIBRATION.md`). These corrections therefore follow that line, not where a car was seen. It is a second drawing of the
circuit, so it can show a wrong shape, but the widenings have no measurement behind them.

- Drawn points were joined by a spline; bends shorter than 30 m were filtered out.
- Where the real car was more than half the reference width + 2.5 m from the line, the line was moved. The largest
  moves are in Melbourne (up to 13 m, near 2.6 and 4.1 km), Singapore (7 m) and Baku (4 m). The other four did not need it.
- Where the car was outside the reference width by less, that side was widened, at most by 2.5 m.

## Estimated

- Widths of the seven rebuilt circuits: one FIA figure for the whole lap (Yas Marina 12, Melbourne 11, Catalunya 11,
  Monaco 10, Singapore 9, Jeddah 12, Baku 9 m), split equally, plus the widening above. Real widths vary: Baku is
  7.6 m at its narrowest, the first Yas Marina hairpin was announced as 20 m wide. Neither is in the data.
- Start line of Monaco, Singapore, Jeddah and Baku: placed like the TUMFTM start lines, which the car passes
  0.39 s before OpenF1's lap start (median of nine circuits, range 0.23 to 0.51 s). Which of the two is right is not
  known. Good to about 15 m relative to the TUMFTM convention.
- DRS zones (in `catalog_v2.py`): where DRS was open on the recorded lap. They end where the driver braked. Good to about 20 m.
  Copied from the output of the build script: copy them again if the reference laps are fetched again.
- Extent of the two banked bends, with 30 m ramps.

## Banking

- Jeddah turn 13: 12 degrees (formula1.com, "The Saudi Arabian Grand Prix by numbers"). A sponsored motorsport.com article says
  "up to 12 percent", which would be 7 degrees. The degrees figure is used.
- Yas Marina turn 9: 5 degrees (the-race.com, quoting a driver). One search summary said nine; no page was found for it.
- Everywhere else 0 because no figure was found, not because the road is known to be flat.

## Known weak points

- Spielberg: the real lap leaves the road by up to 5 m near 3.8 km, and the second source also differs there. The road was left as it is.
- Sakhir: three samples up to 7 m outside near 4.9 km. Road left as it is.
- Singapore is about 0.9 % shorter than the official 4.940 km (the FIA list says 4.927 km).
- Some TUMFTM corners are very tight at the centreline (Spa 6.5 m, Spielberg 6.9 m).

## The eight circuits added on 2026-12-20

Shanghai, MexicoCity, SaoPaulo (Interlagos), Imola, Lusail, Miami, LasVegas, Zandvoort. Built the same way; the files of the
first sixteen did not change. `clock_offset` in the build script still uses the first nine circuits only. The licences are
those of the table above, with the same open question about OpenF1.

| Circuit | Road and widths | Length against the FIA figure [1] | Height difference, published | Reference lap |
|---|---|---|---|---|
| Shanghai | TUMFTM, unchanged | 5446 / 5451 m, -0.1 % | 7.0 m, 7.4 [2] | 90.641 s, 2025 |
| MexicoCity | TUMFTM, start line moved | 4298 / 4304 m, -0.1 % | 2.6 m, 2.8 [2] | 75.586 s, 2025 |
| SaoPaulo | TUMFTM, unchanged | 4305 / 4309 m, -0.1 % | 42.9 m, 43 [2] | 69.511 s, 2025 |
| Imola | f1-circuits, 10 m wide [3] | 4910 / 4909 m, +0.0 % | 34.3 m, about 35 (search summary, page not read) | 74.670 s, 2025 |
| Lusail | f1-circuits, 12 m wide [3] | 5422 / 5419 m, +0.1 % | 4.2 m, 4.2 [4] | 79.387 s, 2025 |
| Miami | f1-circuits, 12 m wide [3] | 5429 / 5412 m, +0.3 % | 3.3 m, none found | 86.204 s, 2025 |
| LasVegas | f1-circuits, 13 m wide [3] | 6218 / 6201 m, +0.3 % | 16.1 m, 5 or 7.4 in unreliable summaries: **unsettled** | 92.312 s, 2024 |
| Zandvoort | f1-circuits, 10 m wide [3] | 4272 / 4259 m, +0.3 % | 8.8 m, 8.9 [5] | 68.662 s, 2025 |

- Reference lap: fastest qualifying lap of 2023-2025 in OpenF1. It need not be the pole lap of one given year.
- Estimated [E]: widths of the five f1-circuits roads (one figure for the whole lap, plus the widening described above), their
  start lines and that of MexicoCity (about 15 m).
- MexicoCity: TUMFTM begins at the line where the race starts. Laps are timed at another line over 200 m before it (both are
  on the FIA circuit map [6]), and that is where the other circuits begin. The origin was moved there; road and widths are TUMFTM's.
- DRS zones open within 50 m of the activation points on the FIA circuit maps [6].
- Shanghai: the real line leaves the road by up to 4.4 m (1.7 % of the samples by more than 2 m); the centreline's tightest
  radius is 5.6 m. Road left as it is.
- Banking of Zandvoort: turn 14 is a right-hander, 18 degrees [7]. Turn 3 is a left-hander that gets steeper towards the
  outside, 4.5 to 19 degrees [8]; one angle per station cannot show that, so the file has 12, about the mean [E].
  Wikipedia gives 18 degrees for "turns 13 and 14" [5]; turn 13 was left flat because the other source names only the last one.
  [7] and [8] were seen as search summaries only. No angle was found for the other seven circuits, so they have 0.

[1] FIA circuit maps 2025, see [6]. [2] formula1.com, "Highs and lows". [3] FIA list of licensed circuits, 2025-12-01
(fia.com/sites/default/files/circuits_fia20251201.pdf). [4] oversteer48.com/lusail-international-circuit-layout.
[5] en.wikipedia.org/wiki/Circuit_Zandvoort. [6] FIA event notes of each 2025 round, fia.com/system/files/decision-document.
[7] formula1.com circuit guide to Zandvoort. [8] motorsport.com, "Turn 3, Fibonacci angles: Zandvoort".

## MIT notice for f1-circuits

Copyright (c) 2019-2025 Tomislav Bacinger

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
