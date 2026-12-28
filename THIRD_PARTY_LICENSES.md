# Third-party licences and notices

The simulator's own code, documentation and pictures are Copyright (c) 2026 AkCodes23 (https://github.com/AkCodes23) and licensed under the PolyForm Noncommercial License 1.0.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Everything else in the table below keeps its own terms and is not covered by that licence.

| Path or source | Licence | Notice and source |
| --- | --- | --- |
| Simulator source code, documentation and pictures (`src/`, `tools/`, `tests/`, `docs/`), except as listed below | PolyForm Noncommercial 1.0.0 | [LICENSE](LICENSE), [NOTICE](NOTICE) |
| FlashSAC networks and losses in `src/f1sim/rl/parallel.py` | MIT | They follow `github.com/Holiday-Robot/FlashSAC`, Copyright (c) 2026 Holiday Robotics. Full text [below](#flashsac). |
| `data/tracks/` | LGPL-3.0 | TUMFTM `racetrack-database`. See [data/tracks/SOURCE.md](data/tracks/SOURCE.md) and [data/tracks/LICENSE](data/tracks/LICENSE). |
| `data/tracks_v2/` (unchanged road centrelines and widths) | LGPL-3.0 | TUMFTM `racetrack-database`. See [data/tracks_v2/SOURCE.md](data/tracks_v2/SOURCE.md). |
| `data/tracks_v2/` (seven rebuilt circuits and five added circuits) | MIT | `github.com/bacinger/f1-circuits`, Copyright (c) 2019-2025 Tomislav Bacinger. Full MIT text in [data/tracks_v2/SOURCE.md](data/tracks_v2/SOURCE.md). |
| `data/tracks_v2/` (width columns of eight circuits, and parts of Miami and Zandvoort) | ODbL 1.0 | Map data (c) OpenStreetMap contributors, Open Database License 1.0. See [data/tracks_v2/SOURCE.md](data/tracks_v2/SOURCE.md). |
| `data/tracks_v2/Zandvoort.csv` (width columns) | CC BY 4.0 | Measured on an aerial photo of 2025 by Beeldmateriaal Nederland, provided by PDOK (`pdok.nl`). The photo is not included. Its height and banking columns come from AHN (Rijkswaterstaat, through PDOK), CC0. |
| `data/pit_lanes_osm/` | ODbL 1.0 | Map data (c) OpenStreetMap contributors, Open Database License 1.0. See [data/pit_lanes_osm/SOURCE.md](data/pit_lanes_osm/SOURCE.md). |
| `data/runoff/` | ODbL 1.0 | Map data (c) OpenStreetMap contributors, Open Database License 1.0 (`openstreetmap.org/copyright`). See [data/runoff/SOURCE.md](data/runoff/SOURCE.md). |
| Team names and emblems (`TEAMS`, `data/local/logos/`) | Trademarks of their owners | Not licensed by this project. See [Trademarks and team assets](#trademarks-and-team-assets). |
| OpenF1 (`openf1.org`) | See note | Raw telemetry is excluded from this repository and fetched locally with `tools/fetch_real_laps.py`. The OpenF1 project publishes its repository under CC BY-NC-SA 4.0, which does not allow commercial use. Derived values (heights, DRS zones, pit-stop and wind statistics, and car calibration figures) are credited where used. [data/tracks_v2/SOURCE.md](data/tracks_v2/SOURCE.md) records the open redistribution question on derived elevation and DRS values. |

## OpenStreetMap notice

Files in `data/runoff/` and `data/pit_lanes_osm/` derive from OpenStreetMap map data under the Open Database License 1.0. Any redistribution of those files must retain the credit to OpenStreetMap contributors and offer them under ODbL 1.0.

## Earlier versions

Everything published here up to commit `da063a3` (23 December 2026), including release `v0.2.0`, came under the MIT License. Copies taken under it keep it. Later versions are under the licence above.

## Trademarks and team assets

This is an unofficial project whose source is public. It is not affiliated with Formula 1, the FIA, or any team. F1 and Formula 1 are trademarks of Formula One Licensing B.V.

`LIVERIES` in `src/f1sim/race/roster.py` defines 11 original invented teams with distinct colours, codes, and numbers. Optional real team names in `TEAMS` and local emblems in `data/local/logos/` are retained for personal, non-commercial use.

## FlashSAC

```text
MIT License

Copyright (c) 2026 Holiday Robotics

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
