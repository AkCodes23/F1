"""A race of rule-based drivers on the corrected car, headless, as a season runs it, with every event written to JSON lines.

    uv run python tools/race_event_log.py Silverstone 52 3        circuit, laps, seed [, cars]  ->  races/Silverstone_3_52.jsonl

Events: control state changes, race-control messages, penalties, pit decisions, cars out, and one line per car per lap
(lap time, place, compound, tyre age, fuel, stops, penalties owed). For bug hunts; nothing else reads it.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from f1sim.race.sessions import RealSimulator, field_of, new_entries

track, laps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cars = int(sys.argv[4]) if len(sys.argv) > 4 else 22
Path("races").mkdir(exist_ok=True)
out = open(f"races/{track}_{seed}_{laps}.jsonl", "w")
def log(**k): out.write(json.dumps(k, default=float) + "\n"); out.flush()

simu = RealSimulator(field_of(new_entries(cars), seed))
assert not simu.models, "expected rule drivers only"
race, control, drivers = simu._open(track, list(range(cars)), laps, seed)
sim = race.sim
print("car", simu.car, "length", sim.tracks[0].length, "fuel kg", sim.condition.state.fuel[0] if hasattr(sim.condition.state,'fuel') else '?', flush=True)
st = sim.condition.state
log(kind="start", track=track, laps=laps, seed=seed, pace=simu.pace.tolist(),
    compound=st.compound.tolist() if hasattr(st, 'compound') else None)
nmsg = npen = npit = 0
state = control.state
lastlap = race.laps_done.copy()
t0 = time.time(); last_print = 0
longest = 140 * laps + 1800
prev_out = race.out.copy()
while not race.finished and race.t < longest:
    race.step(drivers.act()); control.update()
    if control.state != state:
        log(kind="control", t=race.t, frm=int(state), to=int(control.state), leader_laps=int(race.laps_done.max())); state = control.state
    while nmsg < len(control.messages):
        tt, txt = control.messages[nmsg]; log(kind="msg", t=tt, text=txt); nmsg += 1
    pl = control.penalties.log
    while npen < len(pl):
        e = pl[npen]; log(kind="penalty", t=e.time, car=e.car, reason=e.reason, penalty=e.penalty, s=float(sim.s[e.car]), lap=int(race.laps_done[e.car])); npen += 1
    if race.pits:
        while npit < len(race.pits.log):
            c, lp, d = race.pits.log[npit]; log(kind="pit", t=race.t, car=c, lap=lp, decision=str(d)); npit += 1
    newout = race.out & ~prev_out
    for c in np.flatnonzero(newout):
        log(kind="out", t=race.t, car=int(c), s=float(sim.s[c]), lap=int(race.laps_done[c]), v=float(sim.v[c]),
            broken=bool(race.trouble.broken_down[c]))
    prev_out = race.out.copy()
    ld = race.laps_done
    for c in np.flatnonzero(ld > lastlap):
        rec = dict(kind="lap", t=race.t, car=int(c), lap=int(ld[c]), last=float(sim.last_lap[c]), pos=int(race.order.position[c]),
                   v=float(sim.v[c]))
        for name in ("compound", "fuel", "tyre_laps"):
            if hasattr(st, name): rec[name] = float(np.asarray(getattr(st, name))[c])
        for name in ("wear",):
            if hasattr(st, name): rec[name] = np.asarray(getattr(st, name))[c].tolist()
        rec["stops"] = int(race.pits.stops[c]) if race.pits else 0
        rec["pen_s"] = float(control.penalties.seconds[c]); rec["dt_owed"] = int(control.penalties.drive_throughs[c])
        log(**rec)
    lastlap = ld.copy()
    if time.time() - last_print > 60:
        last_print = time.time(); print(f"t={race.t:.0f} leader laps {ld.max()} wall {time.time()-t0:.0f}s state {control.state}", flush=True)
cls = control.classification()
log(kind="end", t=race.t, finished=race.finished, classification=[int(c) for c in cls], laps_done=race.laps_done.tolist(),
    finish_time=race.finish_time.tolist(), out=race.out.tolist(), stops=(race.pits.stops.tolist() if race.pits else None),
    pen_s=control.penalties.time_penalty.tolist() if hasattr(control.penalties.time_penalty,'tolist') else None,
    best=race.best_lap.tolist(), hits=race.hits.tolist(), passes=race.passes.tolist(), wall=time.time()-t0)
print("done", race.t, time.time() - t0, flush=True)
