# What lies beside the 16 current circuits and the 8 waiting ones

Built by `tools/build_runoff.py` on 2026-12-22 from `data/local/osm`, in the coordinates of `data/tracks_v2`.

**Map data (c) OpenStreetMap contributors, Open Database License 1.0** (openstreetmap.org/copyright). These files are derived
from that database: whoever publishes them must keep this credit and offer them under the ODbL. The map was laid on the road's
coordinates in `data/tracks_v2`.

## Files

- `<circuit>.csv`: every 5 m and for each side: up to five bands of ground with their outer edges, the distance to the barrier
  (all in m beyond the white line), the half width of the road when the file was built (`road_m`), and where surface and barrier come from. The last band reaches to the barrier.
- `circuits.json`: how much is mapped, and the road the data belongs to. On any other layout it is not used.

- `walls.json`, `kerbs.json`, `bumps.json`: made by hand, each entry with its mark and source. The build reads `walls.json`; the other
  two are read directly and need no build.

Distances count from the line, which is `road_m` from the centreline. If the road becomes wider, mapped barriers and grounds are
put right when the file is read; published and estimated ones move with the line. A new build is still better.

Sources: `published` and `derived` see below, `osm` mapped, `bridged` a hole of at most 40 m in a mapped barrier, `estimate` everything else.
Surfaces marked `estimate` include the few places named in `track/facts.py`: the gravel there is published, its width is not.

## How much is mapped (share of all places, both sides)

| Circuit | Barrier | Surface |
|---|---|---|
| Austin | 87% | 17% (asphalt) |
| Spielberg | 76% | 0 |
| Spa | 75% | 0 |
| Sakhir | 65% | 0 |
| Montreal | 63% | 0 |
| Suzuka | 57% | 24% (gravel) |
| Silverstone | 46% | 24% (gravel) |
| Monza | 22% | 18% (gravel) |
| Budapest | 15% | 0 |
| Yas Marina | 10% | 0 |
| Catalunya | 5% | 0 |
| Monaco | 4% | 0 |
| Melbourne, Singapore, Jeddah, Baku | 0 | 0 |
| *waiting:* Mexico City | 64% | 5% |
| Imola | 27% | 20% (gravel) |
| Zandvoort | 21% | 0 |
| Interlagos | 9% | 0 |
| Lusail | 6% | 1% |
| Shanghai | 0 | 3% |
| Miami, Las Vegas | 0 | 0 |

`osm` for a surface means that a mapped area crosses that ray. The ground before and behind the area is still an estimate.
Grass was never asked for in `tools/fetch_maps.py`, so grass against asphalt is an estimate everywhere except at Austin.

## Published and derived barriers

| Circuit | What | Mark |
|---|---|---|
| Singapore | turn 3 exit 1.0 m, turn 14 exit 1.5 m from the line | [R] pitpass.com/44790 |
| Montreal | 1.8 m on the left, turns 2 to 3 and 7 to 8 | [R] planetf1.com, 13 track changes |
| Melbourne | turn 1: 108 m, more than the 60 m kept here | [R] motorsport.com, 2017 |
| Jeddah | turns 8, 10, 14: moved back 7.8, 9.4, 7.5 m [R] from an old wall at 1.5 m [E]; side of 8 and 10 [E]. Turn 20 (3.7 to 5 m) left out: its place on our road is not certain | derived |
| Shanghai | outside bends 40 m, turns 1 and 2 60 m | [R] a third party's reading of aerial images, 40 to 100 m |
| Baku | run-off at turns 1, 3 and 15 is published, its 30 m are not | [E] |
| Miami | nothing found | [E] all of it |

`derived` is also a barrier 3 m [E] in front of a mapped grandstand, where nothing nearer is known. That walls stand close to the road at
street circuits is published for Jeddah (racefans.net, 2021/12/07) and Baku; FIA's Appendix O names a verge of 1 to 5 m [R].

## Estimated

- All of `BESIDE` in the build script: ground and barrier beside straights and outside bends, chosen per circuit. No source.
- Where more than 30% of the straights or of the bends of a circuit have a mapped barrier, its median there replaces the figure.
- Run-off zones begin 40 m before a bend and end 80 m behind it.
- The first metre beyond the line is asphalt everywhere. The only mapped road edge, Austin's, lies 0.4 m outside ours (median) and up to
  1.9 m (95%), so a wheel a hand's breadth over our line cannot be said to be on grass. Where real grass meets the line this is too kind.
- No barrier is nearer than 1.5 m unless published, because the width of the road is no better known than that.
- Spa: gravel outside bends. The source in `track/facts.py` says it was planned, not that it was built.

## Known weak points

- On street circuits and at Melbourne the race walls are put up each year. The map shows other walls, so those count only where
  they are nearer than the estimate. Monaco, Singapore, Jeddah and Baku are in effect one guess per circuit.
- The eight waiting circuits have never been driven with this data. At Lusail the map lies up to 6.9 m off our road, at
  Interlagos 6.0, Mexico City 4.9, Shanghai 4.7, Imola 4.2; Lusail has many mapped walls and gravel beds, few of them in reach.
- The map lies up to 5.2 m (95%) off our road at Budapest, 4.0 at Sakhir, 3.4 at Silverstone and Spielberg. The shift is taken
  out over 60 m; what is left shorter than that is an error of the distances.
- At Catalunya and Budapest the few mapped walls may stand behind a nearer barrier that nobody mapped.

## Width of the road, compared and not changed

Only Austin has areas of the road itself (the one at Yas Marina lies 91 m or more from the circuit). The mapped edge lies
0.4 m outside ours (median; 5 to 95%: 1.5 m inside to 1.9 m outside), which is within the error of laying the map on the road. Width tags exist at Suzuka (10 to 15 m), Silverstone (15),
Budapest (15) and Montreal (8). They are round figures for whole stretches and weaker than the measured widths we have.

## Kerbs and banking

- Kerbs: the map's few kerbs are those of ordinary streets. Ours are in `kerbs.json`; a bend sharper than 150 m has them.
- Banking: no figure in degrees was found for any circuit beyond Jeddah turn 13 and Yas Marina turn 9, which are already in.
  Melbourne's turns 3 and 13 got more camber in 2022, but no source says how much.

## Height, checked

Difference between the highest and lowest point, ours against formula1.com ("Highs and lows", 2016), in m: Spa 102.2 / 102.2,
Spielberg 63.3 / 63.5, Monaco 41.4 / 42, Suzuka 40.2 / 40.4, Budapest 34.7 / 34.7, Austin 30.0 / 30.9, Catalunya 29.8 / 29.6,
Baku 26.7 / 26.8, Sakhir 16.6 / 16.9, Monza 12.4 / 12.8, Silverstone 11.3 / 11.3, Yas Marina 10.9 / 10.7, Singapore 5.2 / 5.3,
Montreal 5.1 / 5.2, Melbourne 2.3 / 2.6. Jeddah (2.3) is not in that list.
