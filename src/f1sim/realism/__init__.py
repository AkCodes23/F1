"""One command that says how far "f1-2025-calibrated" is from the real car, on every circuit.

    python -m f1sim.realism                            everything; writes out/realism.json and out/realism.md
    python -m f1sim.realism --quick                    only what follows from the ideal lap
    python -m f1sim.realism --circuits Monza Spa --jobs 3
    python -m f1sim.realism --against old.json         also what got better and worse since that report

figures.py    one figure: real, ours, the miss, its limit and what the data can resolve
lap.py        from the ideal lap: lap time, corners, straights, braking, driving out
cli.py        the command; report.py writes, against.py compares two reports

The ideal lap is that of the car that races at the circuit (its wings, car/race_car.py), on the fastest line of that very car
with its centre on the white line at most. docs/CALIBRATION.md says why ("Which ideal lap").
"""
