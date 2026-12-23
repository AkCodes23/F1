# Pit lanes from the map alone

Built by `tools/build_pit_lanes.py --map-only` from OpenStreetMap ways (ids in the tool), in the coordinates of `data/tracks_v2`.

**Map data (c) OpenStreetMap contributors, Open Database License 1.0** (openstreetmap.org/copyright). These files are derived
from that database: whoever publishes them must keep this credit and offer them under the ODbL.

Nothing here comes from OpenF1: with `--map-only` the tool opens no recording. Where a measured lane is present on a computer
(`data/pit_lanes`, not in the repository), the simulator uses that one instead. Melbourne has no lane on the map and Monaco's has a
hole of about 80 m, so both keep the approximate lane.

- `<circuit>.csv`: middle of the fast lane, about every metre, in driving order: x_m, y_m, source (`osm`, or `estimate` for the
  drawn ends, 45 m each and 130 m at the entry of Lusail), tunnel (1: the map marks a tunnel).
- `lanes.json`: side of the road and of the garages (+1 left, -1 right), limit in km/h, limit lines and middle of the boxes in m along
  the lane, and the road that the lane belongs to.

Course: the same to the centimetre as that of the measured lanes on 18 of the 22 circuits, within 3.8 m on the rest.
**Estimates [E]:** the limit lines are 380 m apart, along the straightest stretch of the lane; the boxes stand round the middle between
them (Baku: 332 m, from the published time of a visit). Against the lines measured on real stops they are off by 40 m in the
median and by up to 150 m, the boxes by 56 m and up to 270 m. So a visit to the pits lasts a few seconds more or less than a real one.
