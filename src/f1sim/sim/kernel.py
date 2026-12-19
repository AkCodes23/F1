"""Compiled inner loops. Each function handles one car; `advance` and `sense` loop over all cars.

To change the physics, replace `step_car`; it only sees the car's own state, inputs and parameters.
"""
import numpy as np
from numba import njit, prange

SEARCH_STATIONS = 12  # first search distance either side of the last known station


PARALLEL_FROM = 48  # with fewer cars, starting the threads costs more than they save (they follow NUMBA_NUM_THREADS)


@njit(cache=True, fastmath=True)
def grip_at(v, p):
    return min(p[6] + p[7] * v * v, p[8])


@njit(cache=True, fastmath=True)
def steer_limit(v, p):
    """Steering is speed sensitive: full input always asks for about 110% of the available grip."""
    return min(p[1], np.arctan(p[0] * 1.1 * grip_at(v, p) / max(v * v, 1.0)))


@njit(cache=True, fastmath=True)
def steer_limits(out, v, p):
    for c in range(len(v)):
        out[c] = steer_limit(v[c], p)


@njit(cache=True, fastmath=True)
def step_car(x, y, heading, v, steer, steer_input, pedal, dt, p):
    target = steer_input * steer_limit(v, p)
    change = p[2] * dt
    steer = steer + min(max(target - steer, -change), change)
    curvature = np.tan(steer) / p[0]
    grip = grip_at(v, p)
    lateral = v * v * abs(curvature)
    if lateral > grip:  # understeer: the car runs wide instead of turning tighter
        curvature *= grip / lateral
        lateral = grip
    free = np.sqrt(max(0.0, 1.0 - (lateral / grip) ** 2))
    if pedal >= 0:
        accel = pedal * min(p[3] / max(v, 1.0), p[9] * grip * free)
    else:
        accel = pedal * grip * max(free, 0.05)
    accel -= p[4] * v * v + p[5]
    v_new = max(0.0, v + accel * dt)
    ds = 0.5 * (v + v_new) * dt
    middle = heading + 0.5 * ds * curvature
    return x + ds * np.cos(middle), y + ds * np.sin(middle), heading + ds * curvature, v_new, steer, lateral / grip


@njit(cache=True, fastmath=True)
def project(x, y, near, n, length, cx, cy, s, wr, wl):
    """Same method as Track.project: widen the search while the best match is on its edge."""
    reach = SEARCH_STATIONS
    while True:
        whole = 2 * reach + 1 >= n
        count = n if whole else 2 * reach + 1
        first = near - count // 2
        best, best_k, best_f = 1e300, 0, 0.0
        for k in range(count):
            i = (first + k) % n
            j = i + 1 if i + 1 < n else 0
            dx, dy = cx[j] - cx[i], cy[j] - cy[i]
            rx, ry = x - cx[i], y - cy[i]
            f = min(max((rx * dx + ry * dy) / (dx * dx + dy * dy), 0.0), 1.0)
            d = (rx - f * dx) ** 2 + (ry - f * dy) ** 2
            if d < best:
                best, best_k, best_f = d, k, f
        if whole or 0 < best_k < count - 1:
            break
        reach *= 2
    i = (first + best_k) % n
    j = i + 1 if i + 1 < n else 0
    dx, dy = cx[j] - cx[i], cy[j] - cy[i]
    side = dx * (y - cy[i]) - dy * (x - cx[i])
    lateral = np.sqrt(best) if side >= 0 else -np.sqrt(best)
    s_here = (s[i] + best_f * np.sqrt(dx * dx + dy * dy)) % length
    return (i, s_here, lateral, wr[i] + best_f * (wr[j] - wr[i]), wl[i] + best_f * (wl[j] - wl[i]))


@njit(cache=True, fastmath=True)
def advance(x, y, heading, v, steer, load, near, s, lateral, right, left, travelled, off,
            actions, active, tid, n, length, cx, cy, ss, wr, wl, p, dt, substeps):
    for c in range(len(x)):
        if not active[c]:
            continue
        t = tid[c]
        a = min(max(actions[c, 0], -1.0), 1.0)
        b = min(max(actions[c, 1], -1.0), 1.0)
        for _ in range(substeps):
            x[c], y[c], heading[c], v[c], steer[c], load[c] = step_car(
                x[c], y[c], heading[c], v[c], steer[c], a, b, dt / substeps, p)
        before = s[c]
        near[c], s[c], lateral[c], right[c], left[c] = project(
            x[c], y[c], near[c], n[t], length[t], cx[t], cy[t], ss[t], wr[t], wl[t])
        half = length[t] / 2
        travelled[c] += (s[c] - before + half) % length[t] - half
        off[c] = not (-right[c] <= lateral[c] <= left[c])


@njit(cache=True, fastmath=True)
def cast_rays(out, x, y, heading, near, n, ex, ey, angles, max_range, back, ahead):
    """Distance from (x, y) to the nearest track edge along each angle.

    A ray can only cross a piece of edge whose two ends lie on different sides of it. That test is cheap and
    rules out nearly all pieces, so the exact crossing is worked out for very few.
    """
    count = back + ahead + 1
    px, py, side = np.empty((2, count)), np.empty((2, count)), np.empty(count)
    for e in range(2):
        i = (near - back) % n
        for k in range(count):
            px[e, k], py[e, k] = ex[e, i] - x, ey[e, i] - y
            i = i + 1 if i + 1 < n else 0
    for r in range(len(angles)):
        ux, uy = np.cos(heading + angles[r]), np.sin(heading + angles[r])
        nearest = max_range
        for e in range(2):
            for k in range(count):
                side[k] = ux * py[e, k] - uy * px[e, k]
            for k in range(count - 1):
                if side[k] * side[k + 1] > 0.0:
                    continue
                ax, ay = px[e, k], py[e, k]
                sx, sy = px[e, k + 1] - ax, py[e, k + 1] - ay
                den = ux * sy - uy * sx
                if abs(den) < 1e-9:
                    continue
                along = (ax * sy - ay * sx) / den
                if 0.0 <= along < nearest:
                    nearest = along
        out[r] = nearest


@njit(cache=True, fastmath=True)
def direction_at(q, n, length, s, theta, turn):
    """Unwrapped track direction at arc length q >= 0, which may run past the end of the lap."""
    laps = np.floor(q / length)
    q -= laps * length
    i = min(int(q / length * n), n - 1)
    while i > 0 and s[i] > q:
        i -= 1
    while i + 1 < n and s[i + 1] <= q:
        i += 1
    s1, th1 = (s[i + 1], theta[i + 1]) if i + 1 < n else (length, theta[0] + turn)
    return theta[i] + (q - s[i]) / (s1 - s[i]) * (th1 - theta[i]) + laps * turn


def sense(obs, cars, *rest) -> None:
    """Fill row i of `obs` with what car cars[i] sees."""
    (_sense_parallel if len(cars) >= PARALLEL_FROM else _sense_serial)(obs, cars, *rest)


@njit(cache=True, fastmath=True)
def _sense_serial(obs, cars, rays, x, y, heading, v, steer, load, near, s, lateral, right, left, last_pedal,
                  tid, n, length, ss, theta, turn, ex, ey, limits, angles, max_range, back, ahead, look):
    for i in range(len(cars)):
        _sense_car(i, cars[i], obs, rays, x, y, heading, v, steer, load, near, s, lateral, right, left, last_pedal,
                   tid, n, length, ss, theta, turn, ex, ey, limits, angles, max_range, back, ahead, look)


@njit(cache=True, fastmath=True, parallel=True)
def _sense_parallel(obs, cars, rays, x, y, heading, v, steer, load, near, s, lateral, right, left, last_pedal,
                    tid, n, length, ss, theta, turn, ex, ey, limits, angles, max_range, back, ahead, look):
    for i in prange(len(cars)):
        _sense_car(i, cars[i], obs, rays, x, y, heading, v, steer, load, near, s, lateral, right, left, last_pedal,
                   tid, n, length, ss, theta, turn, ex, ey, limits, angles, max_range, back, ahead, look)


@njit(cache=True, fastmath=True)
def _sense_car(row, c, obs, rays, x, y, heading, v, steer, load, near, s, lateral, right, left, last_pedal,
               tid, n, length, ss, theta, turn, ex, ey, limits, angles, max_range, back, ahead, look):
    t = tid[c]
    cast_rays(rays[c], x[c], y[c], heading[c], near[c], n[t], ex[t], ey[t], angles, max_range, back, ahead)
    here = direction_at(s[c], n[t], length[t], ss[t], theta[t], turn[t])
    o = obs[row]
    o[0] = v[c] / 100.0
    o[1] = steer[c] / limits[c]
    o[2] = load[c]
    o[3] = last_pedal[c]
    o[4] = np.sin(heading[c] - here)
    o[5] = np.cos(heading[c] - here)
    o[6] = (left[c] - lateral[c]) / 10.0
    o[7] = (right[c] + lateral[c]) / 10.0
    k = 8
    for r in range(len(angles)):
        o[k] = np.sqrt(rays[c, r] / max_range)
        k += 1
    previous = here
    for m in range(1, len(look)):
        d = direction_at(s[c] + look[m], n[t], length[t], ss[t], theta[t], turn[t])
        bend = (d - previous) / (look[m] - look[m - 1])
        o[k] = np.sqrt(abs(bend)) * 3.0 * (1.0 if bend >= 0 else -1.0)
        previous = d
        k += 1
    for m in range(k):
        o[m] = min(max(o[m], -5.0), 5.0)
