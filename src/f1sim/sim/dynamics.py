"""Compiled motion of the dynamic car (parameters: f1sim/car/dynamic.py).

Each axle makes a sideways force from its slip angle (Pacejka curve), reduced by the share of grip that
drive or braking takes. The velocity is in the car's own frame: vx forward, vy to the left.

Simplification: wheels have no speed of their own. Asking for more drive or braking than an axle can give
uses COMBINED_CAP of its grip, and the axle then slides sideways easily. With `slide_loss` in `cond` (off unless
sim/drivetrain.py sets it) asking for far too much also costs grip, which stands for wheelspin and lock-up.
Below BLEND_FROM the tyre model is ill-defined (slip angle of a standing car), so the motion fades into rolling
without slip.
"""
import numpy as np
from numba import njit, prange

from f1sim.car.dynamic import AIR_DENSITY, COMBINED_CAP, GRAVITY, LOAD_REFERENCE, MIN_AXLE_LOAD, TABLE_TOP

from . import kernel
from .kernel import project

BLEND_FROM, BLEND_TO = 3.0, 8.0   # m/s, rolling without slip below, full tyre model above
ROLLING_SETTLE_S = 0.03
STEER_BEYOND_GRIP = 0.12          # rad of lock on top of what steady cornering needs, to reach and correct slides
DRS_PEDAL = 0.5                   # flap stays open above this much throttle
SHIFT_UP_RPM, SHIFT_DOWN_RPM = 11900.0, 10600.0
FULL_POWER_RPM = 10500.0          # the fuel-flow rule caps power above this; below it falls with rpm
IDLE_RPM = 4000.0
COAST_PEDAL = 0.1                 # throttle at which the engine no longer holds the car back [E]
SLIDE_FROM, SLIDE_FULL = 1.1, 1.5 # asked force over the possible one: wheels start to slide, slide completely [E]

# Columns of `force`: averages over the last control step, except the accelerations, which carry over.
FORCE = {name: i for i, name in enumerate((
    "load_front", "load_rear", "slip_front", "slip_rear", "used_front", "used_rear", "ax", "ay", "downforce", "drag",
    "engine_w", "brake_front_w", "brake_rear_w", "friction_front_w", "friction_rear_w"))}
# Columns of `cond`: what surroundings and wear do to each car. Neutral values in NEUTRAL.
COND = {name: i for i, name in enumerate((
    "grip_front", "grip_rear", "extra_mass", "power", "brake_front", "brake_rear", "drag", "lift_front", "lift_rear",
    "slope", "bank", "heave", "coast_w", "slide_loss", "side_push", "yaw_push"))}
NEUTRAL = np.array([1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)


@njit(cache=True, fastmath=False)
def steer_limit(v, max_steer, wheelbase, grip_table):
    u = min(max(v, 0.0), TABLE_TOP - 1e-6)
    i = int(u)
    grip = grip_table[i] + (u - i) * (grip_table[i + 1] - grip_table[i])
    return min(max_steer, wheelbase * grip / max(v * v, 1.0) + STEER_BEYOND_GRIP)


@njit(cache=True)
def steer_limits(out, v, p, grip_table):
    for c in range(len(v)):
        out[c] = steer_limit(v[c], p[6], p[0], grip_table)


@njit(cache=True)
def pacejka(slip, b, c, e):
    """Share of the peak force, -1 to 1."""
    k = b * slip
    return np.sin(c * np.arctan(k - e * (k - np.arctan(k))))


@njit(cache=True)
def axle_grip(mu, load, lateral_shift, mu_load):
    moved = min(lateral_shift, load / 2)
    return max((mu + mu_load * LOAD_REFERENCE) * load - mu_load * (load * load / 2 + 2 * moved * moved), 1.0)


@njit(cache=True)
def kept_when_sliding(asked, most, loss):
    """Share of the force that is left when so much more is asked that the wheels lock or spin."""
    return 1.0 - loss * min(max((asked / most - SLIDE_FROM) / (SLIDE_FULL - SLIDE_FROM), 0.0), 1.0)


@njit(cache=True)
def choose_gear(gear, vx, ratios):
    if gear < len(ratios) and vx / ratios[gear - 1] * 60 > SHIFT_UP_RPM:
        return gear + 1
    if gear > 1 and vx / ratios[gear - 2] * 60 < SHIFT_DOWN_RPM:
        return gear - 1
    return gear


def running_gear(gear, vx, ratios):
    """(gear, engine speed) at which a car that is moved by something else would be."""
    while (chosen := choose_gear(gear, vx, ratios)) != gear:
        gear = chosen
    return gear, max(abs(vx) / ratios[gear - 1] * 60, IDLE_RPM)


@njit(cache=True)
def substep(x, y, heading, vx, vy, yaw, steer, target, pedal, gear, open_flap, dt, p, ratios, f, m):
    """Advance one car by dt. `f` (accelerations in, forces added up) is updated in place."""
    (wheelbase, a, height, width, mass, inertia, _, steer_rate, mu_f, mu_r, mu_load, tb, tc, te,
     lift_area, aero_front, drag_area, drs_drag, drs_lift, rolling, power, rotating, brake, brake_front, traction, brake_grip) = p
    b = wheelbase - a
    mass = mass + m[2]
    steer += min(max(target - steer, -steer_rate * dt), steer_rate * dt)
    speed = np.hypot(vx, vy)

    # Vertical loads
    press = 0.5 * AIR_DENSITY * speed * speed
    lift_f = press * lift_area * aero_front * m[7]
    lift_r = press * lift_area * (1 - aero_front) * m[8] * (drs_lift if open_flap else 1.0)
    weight = mass * max(GRAVITY * np.cos(m[9]) * np.cos(m[10]) + m[11], 0.0)
    shift = mass * f[6] * height / wheelbase
    load_f = max(weight * b / wheelbase + lift_f - shift, MIN_AXLE_LOAD)
    load_r = max(weight * a / wheelbase + lift_r + shift, MIN_AXLE_LOAD)
    side = 0.5 * mass * abs(f[7]) * height / width
    grip_f = axle_grip(mu_f, load_f, side, mu_load) * m[0]
    grip_r = axle_grip(mu_r, load_r, side, mu_load) * m[1]

    # Along the car
    way = 1.0 if vx >= 0 else -1.0
    drive_f = drive_r = 0.0
    taken_f = taken_r = 0.0  # share of each axle's grip used along the car
    coast = m[12] * abs(vx) / max(vx * vx, 100.0)  # N with which the engine holds the rear wheels back
    if pedal >= 0:
        rpm = max(abs(vx) / ratios[gear - 1] * 60, IDLE_RPM)
        available = power * m[3] * (min(rpm / FULL_POWER_RPM, 1.0) if gear > 1 else 1.0)  # 1st slips the clutch
        drive_r = min(pedal * available / max(abs(vx), 1.0), traction * grip_r)
        taken_r = COMBINED_CAP * drive_r / (traction * grip_r)
        if m[13] > 0:
            drive_r *= kept_when_sliding(pedal * available / max(abs(vx), 1.0), traction * grip_r, m[13])
        f[10] += drive_r * max(vx, 0.0)
        if coast > 0 and pedal < COAST_PEDAL:
            drive_r -= way * min(coast * (1 - pedal / COAST_PEDAL), brake_grip * grip_r)
            taken_r = COMBINED_CAP * min(abs(drive_r) / (brake_grip * grip_r), 1.0)
    else:
        drive_f = -way * min(-pedal * brake * brake_front * m[4], brake_grip * grip_f)
        asked_r = max(-pedal * brake * (1 - brake_front) * m[5], coast)  # brake-by-wire counts the engine in
        drive_r = -way * min(asked_r, brake_grip * grip_r)
        whole = COMBINED_CAP / brake_grip  # exactly 1 for a car whose brakes can use all the grip
        taken_f, taken_r = whole * abs(drive_f) / grip_f, whole * abs(drive_r) / grip_r
        if m[13] > 0:
            drive_f *= kept_when_sliding(-pedal * brake * brake_front * m[4], brake_grip * grip_f, m[13])
            drive_r *= kept_when_sliding(asked_r, brake_grip * grip_r, m[13])
        f[11] -= drive_f * vx
        if coast > 0:  # what the engine holds back heats no disc, and the motor cannot harvest it
            drive_r_brakes = -way * max(abs(drive_r) - coast, 0.0)
            f[12] -= drive_r_brakes * vx
        else:
            f[12] -= drive_r * vx

    # Across the car
    ahead = max(abs(vx), 1.0)
    side_f, side_r = vy + a * yaw, vy - b * yaw
    slip_f = np.arctan2(side_f, ahead) - steer * way
    slip_r = np.arctan2(side_r, ahead)
    turn_f = -pacejka(slip_f, tb, tc, te) * grip_f * np.sqrt(1 - taken_f * taken_f)
    turn_r = -pacejka(slip_r, tb, tc, te) * grip_r * np.sqrt(1 - taken_r * taken_r)

    drag = press * drag_area * m[6] * (drs_drag if open_flap else 1.0)
    roll = rolling * (load_f + load_r)
    back, across = drag / max(speed, 1e-3), np.sin(steer)
    along = np.cos(steer)
    push = (drive_f * along + drive_r) / rotating - turn_f * across - back * vx - (roll * way if speed > 0.05 else 0.0)
    pull = turn_f * along + drive_f * across + turn_r - back * vy + m[14]  # m[14], m[15]: wind from the side
    ax = push / mass - GRAVITY * np.sin(m[9])
    ay = pull / mass - GRAVITY * np.sin(m[10])
    spin = (a * (turn_f * along + drive_f * across) - b * turn_r + m[15]) / inertia

    # Fade to rolling without slip at walking pace
    real = min(max((speed - BLEND_FROM) / (BLEND_TO - BLEND_FROM), 0.0), 1.0)
    settle = (1 - real) * min(dt / ROLLING_SETTLE_S, 1.0)
    yaw_rolling = vx * np.tan(steer) / wheelbase
    vx += ax * dt
    vy += real * ay * dt + settle * (yaw_rolling * b - vy)
    new_yaw = yaw + real * spin * dt + settle * (yaw_rolling - yaw)
    # The car's frame turned, the velocity did not. An exact rotation neither adds nor removes energy.
    angle = 0.5 * (yaw + new_yaw) * dt * real
    vx, vy = vx * np.cos(angle) + vy * np.sin(angle), vy * np.cos(angle) - vx * np.sin(angle)
    if speed < BLEND_FROM and vx < 0:
        vx = 0.0
    middle = heading + 0.5 * new_yaw * dt
    x += (vx * np.cos(middle) - vy * np.sin(middle)) * dt
    y += (vx * np.sin(middle) + vy * np.cos(middle)) * dt

    f[0] += load_f
    f[1] += load_r
    f[2] += slip_f * real
    f[3] += slip_r * real
    f[4] += np.hypot(taken_f, turn_f * real / grip_f)
    f[5] += np.hypot(taken_r, turn_r * real / grip_r)
    f[6] = ax
    f[7] = ay * real
    f[8] += lift_f + lift_r
    f[9] += drag
    f[13] += abs(turn_f * np.sin(slip_f)) * speed * real
    f[14] += abs(turn_r * np.sin(slip_r)) * speed * real
    return x, y, heading + new_yaw * dt, vx, vy, new_yaw, steer


@njit(cache=True)
def drive_car(c, state, steer_input, pedal, allowed, dt, substeps, p, ratios, grip_table, force, cond):
    """One control step of car c. `state` is the tuple of per-car arrays in the order used below."""
    x, y, heading, v, vy, yaw_rate, steer, gear, rpm, drs, load = state
    f, h = force[c], dt / substeps
    for k in range(len(f)):
        if k != 6 and k != 7:
            f[k] = 0.0
    drs[c] = allowed[c] and pedal > DRS_PEDAL
    now = (x[c], y[c], heading[c], v[c], vy[c], yaw_rate[c], steer[c])
    for _ in range(substeps):
        target = steer_input * steer_limit(now[3], p[6], p[0], grip_table)
        gear[c] = choose_gear(gear[c], now[3], ratios)
        now = substep(*now, target, pedal, gear[c], drs[c], h, p, ratios, f, cond[c])
    x[c], y[c], heading[c], v[c], vy[c], yaw_rate[c], steer[c] = now
    for k in range(len(f)):
        if k != 6 and k != 7:
            f[k] /= substeps
    rpm[c] = max(abs(v[c]) / ratios[gear[c] - 1] * 60, IDLE_RPM)
    load[c] = max(f[4], f[5])


def advance(state, near, *rest) -> None:
    """Same job as kernel.advance, with the dynamic car."""
    (_advance_parallel if len(near) >= kernel.PARALLEL_FROM else _advance_serial)(state, near, *rest)


@njit(cache=True)
def _advance_serial(state, near, s, lateral, right, left, travelled, off, actions, active, allowed,
            tid, n, length, cx, cy, ss, wr, wl, p, ratios, grip_table, force, cond, dt, substeps, beyond):
    params = (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15],
              p[16], p[17], p[18], p[19], p[20], p[21], p[22], p[23], p[24], p[25])
    for c in range(len(near)):
        if active[c]:
            _advance_car(c, state, near, s, lateral, right, left, travelled, off, actions, active, allowed,
            tid, n, length, cx, cy, ss, wr, wl, params, ratios, grip_table, force, cond, dt, substeps, beyond)


@njit(cache=True, parallel=True)
def _advance_parallel(state, near, s, lateral, right, left, travelled, off, actions, active, allowed,
            tid, n, length, cx, cy, ss, wr, wl, p, ratios, grip_table, force, cond, dt, substeps, beyond):
    params = (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15],
              p[16], p[17], p[18], p[19], p[20], p[21], p[22], p[23], p[24], p[25])
    for c in prange(len(near)):
        if active[c]:
            _advance_car(c, state, near, s, lateral, right, left, travelled, off, actions, active, allowed,
            tid, n, length, cx, cy, ss, wr, wl, params, ratios, grip_table, force, cond, dt, substeps, beyond)


@njit(cache=True)
def _advance_car(c, state, near, s, lateral, right, left, travelled, off, actions, active, allowed,
            tid, n, length, cx, cy, ss, wr, wl, params, ratios, grip_table, force, cond, dt, substeps, beyond):
    x, y = state[0], state[1]
    t = tid[c]
    drive_car(c, state, min(max(actions[c, 0], -1.0), 1.0), min(max(actions[c, 1], -1.0), 1.0), allowed,
              dt, substeps, params, ratios, grip_table, force, cond)
    before = s[c]
    near[c], s[c], lateral[c], right[c], left[c] = project(
        x[c], y[c], near[c], n[t], length[t], cx[t], cy[t], ss[t], wr[t], wl[t])
    half = length[t] / 2
    travelled[c] += (s[c] - before + half) % length[t] - half
    off[c] = not (-right[c] - beyond <= lateral[c] <= left[c] + beyond)
