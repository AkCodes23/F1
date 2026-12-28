# Track data, version 2

Twenty-four circuits in their current layouts. Built by `tools/build_tracks.py`, fetched and built 2026-12-19; eight were added
on 2026-12-20 and have their own section below. The sections before it describe the first sixteen.
`data/tracks` holds the older data and is unchanged.

Columns: x_m, y_m, w_tr_right_m, w_tr_left_m, z_m, banking_deg.
The widths are measured from the drawn line x, y, which is only an axis: where one side is wider, the road lies further to that side.
Built in this order: `tools/build_tracks.py`, `tools/build_widths.py`, `tools/measure_edges.py NAME --photo FILE --write` (Miami, Zandvoort), `tools/build_heights.py NAME --write` (Austin, Miami; Zandvoort with `--banking`). `widths.json` says for every
stretch where its centre and width come from and whether they are measured, derived or estimated.
Driving direction, first row at the start line. z is the height above the start line.
Banking is positive where the left edge is higher, so a banked left-hand bend is negative.

## Sources and licences

| Data | Source | Licence |
|---|---|---|
| Road and widths of Monza, Silverstone, Spa, Suzuka, Budapest, Spielberg, Sakhir, Montreal, Austin | TUMFTM racetrack-database, unchanged, see `data/tracks/SOURCE.md` | LGPL-3.0, text in `data/tracks/LICENSE` |
| Road of Yas Marina, Melbourne, Catalunya, Monaco, Singapore, Jeddah, Baku | github.com/bacinger/f1-circuits, commit fda4a2f74728fa033c81ba8d3b628966a4a095d2, corrected as described below | MIT, notice below |
| Start line of Yas Marina, Melbourne, Catalunya | transferred from the older TUMFTM layout | LGPL-3.0 |
| Height, DRS zones, corrections of road and widths, start line of the four new circuits | fastest qualifying lap of 2023-2025, OpenF1 (openf1.org), `tools/fetch_real_laps.py` | Derived values only, credited to OpenF1. The raw laps are not in this repository. |
| Edges of Zandvoort (2026-12-28) | Aerial photo of 2025, 8 cm, Beeldmateriaal Nederland through PDOK, `tools/measure_edges.py` | CC BY 4.0. The photo is not in this repository. |
| Edges of Miami (2026-12-28) | Aerial photo of 11 January 2023, 0.3 m, U.S. Geological Survey, The National Map, `tools/measure_edges.py` | public domain |
| Edges of eight circuits, and of Miami and Zandvoort where the photo hides them (2026-12-22, see "Widths and edges") | OpenStreetMap, (c) OpenStreetMap contributors, `tools/build_widths.py` | ODbL 1.0: the width columns of these files are a derived database under it |
| Edges of Yas Marina, Melbourne, Catalunya where the road did not change | older TUMFTM layouts in `data/tracks` | LGPL-3.0 |
| Height and banking of Zandvoort (2026-12-28) | AHN, ground model of 0.5 m, flown 2020 to 2022, Rijkswaterstaat through PDOK, `tools/build_heights.py` | CC0. The survey is not in this repository. |
| Height of Austin and Miami | U.S. Geological Survey, 3D Elevation Program, 1 m lidar, `tools/build_heights.py` | public domain |
| Widths of the seven rebuilt circuits | "Reference width" in the FIA list of licensed circuits, 2025-10-02 (fia.com/sites/default/files/circuits_fia20251002.pdf) | single facts |

The f1-circuits author names a Google My Maps drawing as the initial source. The MIT licence is the author's own statement.
OpenStreetMap was used only to check: the f1-circuits lines of Jeddah and Yas Marina lie within a median of 1.0 m and
0.9 m of it (95 %: 2.5 m and 1.8 m). Since 2026-12-22 the edges of ten circuits rested on it (eight since 2026-12-28), the lines x, y still do not.

## Widths and edges (2026-12-22)

No lap time and no driven line was used. Share of the lap by mark:

| Circuit | Measured | Derived | Estimated | From |
|---|---|---|---|---|
| Catalunya | 92 % | | 8 % | TUMFTM's older layout; the new last corners 11 m [1] |
| YasMarina | 78 % | 2 % | 20 % | TUMFTM's older layout; turn 5 20 m [2]; the new corners 12 m [1] |
| Melbourne | 84 % | 7 % | 8 % | TUMFTM's older layout, widened to the right at turns 1, 3, 6, 11 and 13 by 2.5, 4, 7.5, 3 and 3.5 m [3] |
| Baku | | 35 % | 65 % | map centre; lanes x 3.25 m - 1 m for walls [E], at most 15 m; turns 8 and 9 7.6 m [4]; otherwise 9 m [1] |
| Singapore | | 42 % | 58 % | the same, otherwise 9 m [1] |
| Zandvoort | 98 % | 2 % | | aerial photo, see below; under a bridge the map centre and its width tag, 10 m |
| Miami | 76 % | 1 % | 23 % | aerial photo, see below; where it hides the road, as Jeddah |
| Jeddah | | 12 % | 88 % | map centre, 12 m [1]; 15 m from the grid to the exit of turn 1, the least the rules allow [5] |
| Imola, Lusail | | | 100 % | map centre, 10 and 12 m [1] |

- Width changes are smoothed over 10 m (one standard deviation), the axis stays at least 3 m inside the road.
- The mark is that of the width. The centre is mapped (about 1 to 2 m) except where `widths.json` says "f1-circuits".
- Check at Austin: the mapped road surface agrees with the TUMFTM edges to 1 to 2 m, 5 m at one outer edge.
- Singapore: OpenF1's snapped line leaves the new road by over 2 m on 7 % of the samples, mostly at apexes where only the 9 m are
  known. The real road may be wider there. That line may not define a width, so nothing was changed.
- Monaco is unchanged: the map gives a centre but no more than two lanes for the width, and that centre is no better known than the drawn
  one (up to 2 m apart). Tried, it changed the ideal lap by 0.1 s and sent the rule-based driver off at the pool on cold tyres.
- Las Vegas still waits: the two carriageways of Sands Avenue lie 13 m apart and the map does not say which part of them is raced on.
- Not found: corner widths of Monaco, Jeddah, Imola and Lusail.

[1] FIA list of licensed circuits. [2] speedcafe.com/yas-marina-shows-off-circuit-modifications. [3] grandprix.com.au, facts about the
circuit changes. [4] formula1.com circuit guide to Baku. [5] FIA International Sporting Code, Appendix O 2025, article 7.3.

## Edges from aerial photos (2026-12-28)

`tools/measure_edges.py` lays the photo out straight along the lap and follows the painted line on either side. The line x, y is unchanged. Where
the photo hides the road (a flyover and shade at Miami, bridges at both) or no line is clear for more than 60 m, the older edges stay.

| Circuit | Measured | Road width, 5 / 50 / 95 % of the lap | Before |
|---|---|---|---|
| Zandvoort | 98 % | 9.0 / 12.2 / 15.0 m | 10 m all round |
| Miami | 76 % | 11.8 / 12.7 / 16.3 m | 12 m, 15 m at the start |

- Both were followed by eye on the straightened photos too. A line is about 0.15 m wide, a point of the Miami photo 0.3 m.
- The photo of Miami was taken in January 2023, between its first and second race. Anything changed at the edges since then is not in it.
- Baku, Singapore, Jeddah and Lusail: no free photo that is sharp enough was found. The open photos of Melbourne are older than its layout.

## Height and crossfall from the air (2026-12-22)

Austin (flown January to March 2017) and Miami (December 2023 to May 2024), 1 m grid, a plane laid through the road at every station.

| Circuit | Height range, from the car's log | From the survey | Published | Difference along the lap | Crossfall, median size |
|---|---|---|---|---|---|
| Austin | 30.0 m | 30.8 m | 30.9 m | 0.16 m rms | 1.4 degrees, at most 4.3 |
| Miami | 3.3 m | 3.5 m | none | 0.07 m rms | about 1 degree |

**Zandvoort (2026-12-28)** has both from the survey: found on 98 % of the lap, range 8.7 m (8.9 published), 0.28 m rms from the car's log. The last
bend is 17 degrees (18 published), turn 3 10 on the average of its width (4.5 to 19 published), and 32 % of the lap has over 2.3, nearly all of it
bends that fall inwards. The file holds what is beyond the 1.3 of any road, so at most 15.7. Before, only those two bends were banked.

Appendix O 7.5 asks for 1.5 to 3 %, 2.25 % is 1.3 degrees. Every road falls like that, the other files have 0 for it, and the tyre grip was
fitted on them: with the whole fall Austin came out 1.2 % quicker by counting it twice. Beyond 1.3 degrees Austin has up to 3.1, in turn 1
about 2 to 3 from 600 to 710 m, and Miami up to 0.9. **The files hold the surveyed heights but not this banking** (`--banking` writes
it): with it the rule-based driver in "f1-2025" leaves the road in turn 1. It would make the ideal lap 0.3 % quicker. Silverstone (Environment Agency) could not be fetched: the host was refused. The tool
reads any GeoTIFF or .asc raster with `--raster`.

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

- (Until 2026-12-22, replaced by "Widths and edges" above.) Widths of the seven rebuilt circuits: one FIA figure for the whole lap (Yas Marina 12, Melbourne 11, Catalunya 11,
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
- Zandvoort: surveyed, see "Height and crossfall from the air".
- Everywhere else 0 because no figure was found, not because the road is known to be flat.

## Known weak points

- Spielberg: the real lap leaves the road by up to 5 m near 3.8 km, and the second source also differs there. The road was left as it is.
- Sakhir: three samples up to 7 m outside near 4.9 km. Road left as it is.
- Singapore is about 0.9 % shorter than the official 4.940 km (the FIA list says 4.927 km).
- Some TUMFTM corners are very tight at the centreline (Spa 6.5 m, Spielberg 6.9 m).

## The eight circuits added on 2026-12-20

Shanghai, MexicoCity, SaoPaulo (Interlagos), Imola, Lusail, Miami, LasVegas, Zandvoort. Built the same way; the files of the
first sixteen did not change. `clock_offset` in the build script still uses the first nine circuits only. The licences are
those of the table above.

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
- (Until 2026-12-28, replaced by the survey above.) Banking of Zandvoort: turn 14 is a right-hander, 18 degrees [7]. Turn 3 is a left-hander that gets steeper towards the
  outside, 4.5 to 19 degrees [8]; one angle per station cannot show that, so the file has 12, about the mean [E].
  motorsport.com (article 6659050) gives 15 to 18 for the last corner. Wikipedia gives 18 degrees for "turns 13 and 14" [5]; turn 13 was left flat because the other source names only the last one.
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
