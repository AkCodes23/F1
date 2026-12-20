"""Runs the race of race_event_log.py again up to t0 and prints the state of some cars until t1, every `every` steps.

    uv run python tools/race_trace.py Silverstone 52 3 215 217.4 7,9 [every=4]
"""
import sys, numpy as np
from f1sim.race.sessions import RealSimulator, field_of, new_entries
track, laps, seed, t0, t1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
cars = [int(c) for c in sys.argv[6].split(",")]
simu = RealSimulator(field_of(new_entries(22), seed))
race, control, drivers = simu._open(track, list(range(22)), laps, seed)
sim = race.sim
k = 0
while race.t < t1 and not race.finished:
    a = drivers.act()
    if race.t >= t0 and k % int(sys.argv[7] if len(sys.argv) > 7 else 4) == 0:
        bl = control.blue
        print(f"t={race.t:7.2f} st={control.state} " + " | ".join(
            f"c{c} s={sim.s[c]:7.1f} lat={sim.lateral[c]:5.2f} v={sim.v[c]:5.1f} vy={sim.vy[c]:5.2f} act=({a[c,0]:+.2f},{a[c,1]:+.2f}) pos={race.order.position[c]} lap={race.laps_done[c]} blue={int(bl[c])} out={int(race.out[c])} hit={race.hits[c]} lim={control.speed_limit[c]:.0f} pit={race.pits.calls[c]} inl={int(race.pits.inside[c])}"
            for c in cars), flush=True)
    race.step(a); control.update(); k += 1
