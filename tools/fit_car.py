"""Measure grip, power, drag and braking in real laps and fit the dynamic car to them.

    python tools/fit_car.py
Uses only the four calibration circuits. Each quantity is fitted to its own measurement, never to lap
time, so that the lap times printed by f1sim.validate stay an independent check.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import minimum_filter1d
from scipy.signal import savgol_filter

from f1sim.car.dynamic import AIR_DENSITY, GRAVITY, DynamicCar
from f1sim.car.params import CARS
from f1sim.validate import DRS_OPEN, FITTED_ON, REFERENCE

STEP_S = 0.1
BIN_KMH = 20
MIN_SAMPLES = 8
CORNER_SHARE = 90   # percentile taken as "at the limit" in each speed band
CORNER_TOP_KMH = 240  # faster corners are taken flat, so they show what was needed and not what was possible
LIFT_PRIOR = (5.5, 0.5)  # m^2, estimate and how far the fit may wander: grip and downforce are hard to tell apart
BRAKE_FROM, BRAKE_TO = 260 / 3.6, 130 / 3.6
SETTLED = 5         # samples of full throttle either side, so that gear changes and pedal ramps are left out


def samples(circuit: str) -> dict[str, np.ndarray]:
    """Evenly timed speed, cornering and along-track acceleration of one real lap (slope removed)."""
    d = np.genfromtxt(REFERENCE / f"{circuit}.csv", delimiter=",", names=True)
    total = json.loads((REFERENCE / "laps.json").read_text())[circuit]["lap_s"]
    t = np.arange(0, total, STEP_S)
    at = lambda name: np.interp(t, d["time"], d[name])
    smooth = lambda y: savgol_filter(y, 11, 2)
    v = at("speed") / 3.6
    heading = np.unwrap(np.arctan2(np.gradient(smooth(at("y"))), np.gradient(smooth(at("x")))))
    climb = np.gradient(smooth(at("z"))) / np.maximum(v * STEP_S, 1.0)
    along = savgol_filter(v, 7, 1, deriv=1, delta=STEP_S)
    flap = d["drs"][np.clip(np.searchsorted(d["time"], t), 0, len(d) - 1)] >= DRS_OPEN
    return {"v": v, "lateral": np.abs(v * savgol_filter(heading, 9, 1, deriv=1, delta=STEP_S)),
            "along": along + GRAVITY * np.clip(climb, -0.2, 0.2), "throttle": at("throttle"), "brake": at("brake"), "flap": flap}


def pooled(circuits) -> dict[str, np.ndarray]:
    parts = [samples(c) for c in circuits]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def envelope(v, value, share, low=60, high=300) -> tuple[np.ndarray, np.ndarray]:
    """(speed, limit) per speed band with enough samples."""
    rows = []
    for lo in range(low, high, BIN_KMH):
        band = (v * 3.6 >= lo) & (v * 3.6 < lo + BIN_KMH)
        if band.sum() >= MIN_SAMPLES:
            rows.append(((lo + BIN_KMH / 2) / 3.6, np.percentile(value[band], share)))
    return tuple(np.array(rows).T)


def fit_grip(car: DynamicCar, real) -> DynamicCar:
    cornering = real["lateral"] > 1.5 * GRAVITY
    v, limit = envelope(real["v"][cornering], real["lateral"][cornering], CORNER_SHARE, high=CORNER_TOP_KMH)
    ratio = car.mu_rear / car.mu_front

    def with_(x):
        return replace(car, mu_front=x[0], mu_rear=x[0] * ratio, lift_area=x[1], mu_load=x[2] * 1e-5)

    fit = least_squares(lambda x: np.append(with_(x).grip(v) / limit - 1, 0.05 * (x[1] - LIFT_PRIOR[0]) / LIFT_PRIOR[1]), [car.mu_front, car.lift_area, car.mu_load * 1e5],
                        bounds=([1.3, 3.5, 2.0], [2.6, 7.0, 15.0]), loss="soft_l1", f_scale=0.05, diff_step=1e-3)
    result = with_(fit.x)
    print("cornering  km/h :", *(f"{x * 3.6:5.0f}" for x in v))
    print("           real g:", *(f"{x / GRAVITY:5.2f}" for x in limit))
    print("           car g :", *(f"{x / GRAVITY:5.2f}" for x in result.grip(v)))
    return result


def fit_power(car: DynamicCar, real) -> DynamicCar:
    """Full throttle, nearly straight, above the speed where the tyres limit."""
    flat_out = minimum_filter1d(real["throttle"], 2 * SETTLED + 1) >= 99
    use = flat_out & (real["lateral"] < 0.7 * GRAVITY) & (real["v"] > 45)
    v, along, flap = real["v"][use], real["along"][use], real["flap"][use]

    def model(x):
        trial = replace(car, power=x[0] * 1e5, drag_area=x[1], drs_drag=x[2])
        saved = 0.5 * AIR_DENSITY * trial.drag_area * (1 - trial.drs_drag) * v**2 * flap
        return (trial.power / v / trial.rotating - trial.drag_force(v) + saved) / trial.mass

    fit = least_squares(lambda x: model(x) - along, [7.2, 1.35, 0.8], bounds=([5, 0.7, 0.6], [9, 2.2, 1.0]), loss="soft_l1", f_scale=0.5)
    print(f"power: {use.sum()} samples, typical error {np.median(np.abs(model(fit.x) - along)):.2f} m/s^2")
    for lo in range(160, 340, 20):
        band = (v * 3.6 >= lo) & (v * 3.6 < lo + 20)
        if band.any():
            print(f"  {lo + 10} km/h: real {np.median(along[band]):5.2f}  car {np.median(model(fit.x)[band]):5.2f} m/s^2  ({flap[band].mean():.0%} DRS)")
    return replace(car, power=fit.x[0] * 1e5, drag_area=fit.x[1], drs_drag=fit.x[2])


def braking_zones(circuit: str) -> list[float]:
    """Mean deceleration (m/s^2) of each straight-line stop from BRAKE_FROM to BRAKE_TO, from the raw samples."""
    d = np.genfromtxt(REFERENCE / f"{circuit}.csv", delimiter=",", names=True)
    t, v = d["time"], d["speed"] / 3.6
    stops = []
    for i in np.flatnonzero((v[:-1] >= BRAKE_FROM) & (v[1:] < BRAKE_FROM)):
        after = np.flatnonzero(v[i:] <= BRAKE_TO)
        if not len(after) or after[0] < 2 or (np.diff(v[i: i + after[0] + 1]) > 0).any():
            continue
        j = i + after[0]
        crossing = lambda k, level: t[k] + (v[k] - level) / (v[k] - v[k + 1]) * (t[k + 1] - t[k])
        stops.append((BRAKE_FROM - BRAKE_TO) / (crossing(j - 1, BRAKE_TO) - crossing(i, BRAKE_FROM)))
    return stops


def check_braking(car: DynamicCar) -> None:
    v = np.linspace(BRAKE_TO, BRAKE_FROM, 50)
    ours = (BRAKE_FROM - BRAKE_TO) / np.trapezoid([1 / car.slowing_down(x, 1.0) for x in v], v)
    print(f"braking 260 to 130 km/h, mean g: car {ours / GRAVITY:.2f}, real", *(
        f"{c} {'/'.join(f'{x / GRAVITY:.2f}' for x in sorted(braking_zones(c), reverse=True))}" for c in FITTED_ON))


def main() -> None:
    real = pooled(FITTED_ON)
    car = fit_power(fit_grip(CARS["f1-2025"], real), real)
    check_braking(car)
    for name in ("mu_front", "mu_rear", "mu_load", "lift_area", "power", "drag_area", "drs_drag"):
        print(f"{name:10} {getattr(CARS['f1-2025'], name):12.5g} -> {getattr(car, name):12.5g}")


if __name__ == "__main__":
    main()
