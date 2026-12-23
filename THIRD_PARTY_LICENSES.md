# Third-party licences and notices

The simulator source code in this repository is licensed under the MIT License. See [LICENSE](LICENSE). Data files under `data/` keep their original licences.

| Path or source | Licence | Notice and source |
| --- | --- | --- |
| Simulator source code (`src/`, `tools/`, `tests/`) | MIT | [LICENSE](LICENSE) |
| `data/tracks/` | LGPL-3.0 | TUMFTM `racetrack-database`. See [data/tracks/SOURCE.md](data/tracks/SOURCE.md) and [data/tracks/LICENSE](data/tracks/LICENSE). |
| `data/tracks_v2/` (unchanged road centrelines and widths) | LGPL-3.0 | TUMFTM `racetrack-database`. See [data/tracks_v2/SOURCE.md](data/tracks_v2/SOURCE.md). |
| `data/tracks_v2/` (seven rebuilt circuits and five added circuits) | MIT | `github.com/bacinger/f1-circuits`, Copyright (c) 2019-2025 Tomislav Bacinger. Full MIT text in [data/tracks_v2/SOURCE.md](data/tracks_v2/SOURCE.md). |
| `data/tracks_v2/` (width columns of ten circuits) | ODbL 1.0 | Map data (c) OpenStreetMap contributors, Open Database License 1.0. See [data/tracks_v2/SOURCE.md](data/tracks_v2/SOURCE.md). |
| `data/pit_lanes_osm/` | ODbL 1.0 | Map data (c) OpenStreetMap contributors, Open Database License 1.0. See [data/pit_lanes_osm/SOURCE.md](data/pit_lanes_osm/SOURCE.md). |
| `data/runoff/` | ODbL 1.0 | Map data (c) OpenStreetMap contributors, Open Database License 1.0 (`openstreetmap.org/copyright`). See [data/runoff/SOURCE.md](data/runoff/SOURCE.md). |
| OpenF1 (`openf1.org`) | See note | Raw telemetry is excluded from this repository and fetched locally with `tools/fetch_real_laps.py`. Derived values (heights, DRS zones, pit-stop and wind statistics, and car calibration figures) are credited where used. [data/tracks_v2/SOURCE.md](data/tracks_v2/SOURCE.md) records the open redistribution question on derived elevation and DRS values. |

## OpenStreetMap notice

Files in `data/runoff/` and `data/pit_lanes_osm/` derive from OpenStreetMap map data under the Open Database License 1.0. Any redistribution of those files must retain the credit to OpenStreetMap contributors and offer them under ODbL 1.0.

## Trademarks and team assets

This is an unofficial open-source project. It is not affiliated with Formula 1, the FIA, or any team. F1 and Formula 1 are trademarks of Formula One Licensing B.V.

`LIVERIES` in `src/f1sim/race/roster.py` defines 11 original invented teams with distinct colours, codes, and numbers. Optional real team names in `TEAMS` and local emblems in `data/local/logos/` are retained for personal, non-commercial use.
