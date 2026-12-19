# Track data, version 2

Sixteen circuits in their current layouts. Built by `tools/build_tracks.py`, fetched and built 2026-12-19.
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
| Height, DRS zones, corrections of road and widths, start line of the four new circuits | fastest qualifying lap of 2023-2025, OpenF1 (openf1.org), `tools/fetch_real_laps.py` | The raw laps are not in this repository. These files hold only circuit geometry derived from them: smoothed height, line and width corrections. |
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
