"""The shape of a 2025 Formula 1 car, made in code. Axes: x right, y up from the road, z forward from the middle of the car.

[R] FIA technical regulations 2022 to 2025 (issue 5 of 2022: art. 3.4.1 no more than 1000 mm from the centre plane,
3.4.2 wheelbase up to 3600 mm, 3.9.1 at most four elements in the front wing, 3.10.1 two in the rear wing, 3.10.10 DRS gap up
to 85 mm, 3.6.4 mirrors 160 x 80 x 75 mm, 3.8.1 tailpipe 550 mm behind the rear axle), Pirelli 305/720-18 and 405/720-18.
[E] everything else, drawn by eye: it is the shape of no particular team.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .car_shape import Solid, body, box, flat_edges, join, mirrored, moved, plate, rod, turned, wing

LENGTH_M, WIDTH_M = 5.6, 2.0          # that the numbers below are for; other cars are stretched
WHEEL_RADIUS_M, FRONT_WIDE_M, REAR_WIDE_M = 0.36, 0.305, 0.405
RIM_RADIUS_M = 0.232                  # an 18-inch rim
FRONT_AXLE, REAR_AXLE = 0.307, -0.336  # share of the length, from the middle
FRONT_Z, REAR_Z = FRONT_AXLE * LENGTH_M, REAR_AXLE * LENGTH_M

PAINT, ACCENT, CARBON, TYRE, RIM, HELMET, VISOR, METAL, RAIN_LIGHT, HOLE, GLOW, CAMERA, CLOTH, TAIL_LED, SCREEN, HEADLIGHT, BEACON = range(17)   # the last two on the safety car only
BODY, WHEEL, HUB, FLAP, NOSE, STEERING = 0, 1, 5, 7, 8, 9   # wheels are 1..4 (front left, front right, rears), front hubs 5 and 6


class Detail(NamedTuple):
    ring: int      # points round a body
    along: float   # share of the rings along it
    foil: int      # points round a wing section
    wheel: int     # sides of a wheel
    small: bool    # mirrors, arms, winglets and the like


NEAR, MIDDLE, FAR = Detail(36, 1.0, 14, 40, True), Detail(18, 0.5, 8, 20, True), Detail(10, 0.3, 4, 10, False)


def _n(count: float, d: Detail, least: int = 3) -> int:
    return max(least, round(count * d.along))


# ---------------------------------------------------------------- body

def hull(d: Detail) -> Solid:
    """Nose and survival cell, from the tip to behind the driver."""
    # z, x, y, half width, up, down, power up, power down
    chassis = [(-0.55, 0, 0.36, 0.20, 0.22, 0.26, 2.6, 5), (-0.20, 0, 0.37, 0.335, 0.225, 0.27, 3.0, 5),
               (0.20, 0, 0.38, 0.345, 0.235, 0.28, 3.4, 5), (0.62, 0, 0.40, 0.315, 0.245, 0.27, 3.6, 5),
               (1.02, 0, 0.42, 0.245, 0.235, 0.24, 3.4, 4.5), (1.42, 0, 0.43, 0.185, 0.205, 0.19, 3.2, 4),
               (1.80, 0, 0.415, 0.160, 0.165, 0.155, 3.0, 3.4)]
    nose = [(1.80, 0, 0.415, 0.160, 0.165, 0.155, 3.0, 3.4), (2.10, 0, 0.365, 0.142, 0.125, 0.130, 2.8, 3),
            (2.36, 0, 0.295, 0.122, 0.090, 0.095, 2.6, 2.8), (2.54, 0, 0.240, 0.100, 0.062, 0.066, 2.4, 2.4),
            (2.63, 0, 0.212, 0.070, 0.038, 0.042, 2.2, 2.2), (2.66, 0, 0.204, 0.030, 0.014, 0.018, 2, 2)]
    return join([body(chassis, d.ring, _n(22, d, 6), PAINT, caps=(True, False)),
                 body(nose, d.ring, _n(16, d, 5), PAINT, NOSE, caps=(True, True))])


def engine_cover(d: Detail) -> Solid:
    """Roll hoop, air intake, the cover down to the tail, and the fin on it."""
    cover = [(-2.42, 0, 0.42, 0.070, 0.075, 0.080, 2.2, 2.2), (-2.10, 0, 0.42, 0.115, 0.130, 0.16, 2.2, 2.4),
             (-1.70, 0, 0.42, 0.150, 0.220, 0.26, 2.0, 3), (-1.20, 0, 0.42, 0.190, 0.350, 0.30, 1.8, 3.6),
             (-0.75, 0, 0.42, 0.225, 0.480, 0.32, 1.7, 4), (-0.42, 0, 0.42, 0.250, 0.548, 0.32, 1.75, 4)]
    hoop = [(-0.46, 0, 0.845, 0.115, 0.124, 0.25, 2.4, 2.0), (-0.30, 0, 0.865, 0.112, 0.112, 0.16, 2.5, 2.0),
            (-0.20, 0, 0.872, 0.106, 0.104, 0.105, 2.5, 2.2), (-0.185, 0, 0.872, 0.098, 0.096, 0.097, 2.5, 2.2)]
    parts = [body(cover, d.ring, _n(24, d, 6), PAINT), body(hoop, max(8, d.ring * 2 // 3), _n(7, d), PAINT, caps=(True, False)),
             body([(-0.30, 0, 0.872, 0.090, 0.088, 0.090, 2.5, 2.2), (-0.200, 0, 0.872, 0.097, 0.095, 0.096, 2.5, 2.2)],
                  max(8, d.ring * 2 // 3), 2, HOLE, caps=(False, True)),
             plate([(-1.02, 0.70), (-0.70, 0.86), (-1.05, 0.885), (-2.02, 0.800), (-2.10, 0.755), (-2.05, 0.50), (-1.6, 0.56)][::-1],
                   0.0, 0.012, ACCENT)]
    if d.small:   # the bar in the intake, and the tailpipe
        parts += [box((0, 0.872, -0.19), (0.010, 0.19, 0.02), CARBON),
                  turned_along_z([(-2.44, 0.066), (-2.36, 0.070)], max(8, d.ring // 2), METAL, (0, 0.42)),
                  turned_along_z([(-2.42, 0.055), (-2.41, 0.0)], max(8, d.ring // 2), HOLE, (0, 0.42), out=-1)]
    return join(parts)


def turned_along_z(profile, sides: int, material: int, at, out: int = 1) -> Solid:
    """Turned round an axis along the car at (x, y): (z, radius) pairs."""
    made = turned([(z, r) for z, r in profile], sides, material)
    swap = lambda v: np.column_stack([v[:, 2], v[:, 1], v[:, 0]])
    return moved(made._replace(vertices=swap(made.vertices), normals=swap(made.normals) * out,
                               triangles=made.triangles[:, ::-1] if out > 0 else made.triangles), (*at, 0))


def sidepod(d: Detail) -> Solid:
    """The right one: a wide inlet high up, cut away below it, and a top that falls to the floor at the back."""
    # z, x, y, half width, up, down, power up, power down
    pod = [(-1.98, 0.215, 0.235, 0.105, 0.045, 0.11, 2.2, 3), (-1.62, 0.290, 0.265, 0.175, 0.085, 0.14, 2.4, 3),
           (-1.22, 0.370, 0.330, 0.260, 0.130, 0.20, 2.8, 2.6), (-0.82, 0.430, 0.400, 0.300, 0.160, 0.25, 3.2, 2.1),
           (-0.42, 0.460, 0.455, 0.305, 0.160, 0.29, 3.6, 1.55), (-0.08, 0.470, 0.490, 0.290, 0.142, 0.29, 3.8, 1.25),
           (0.16, 0.470, 0.505, 0.265, 0.120, 0.22, 3.8, 1.20), (0.27, 0.470, 0.512, 0.240, 0.100, 0.13, 3.6, 1.5),
           (0.30, 0.470, 0.514, 0.225, 0.088, 0.085, 3.4, 2.6)]
    inlet = [(0.18, 0.470, 0.514, 0.205, 0.060, 0.058, 3.4, 3.0), (0.298, 0.470, 0.514, 0.222, 0.084, 0.080, 3.4, 2.7)]
    lip = [(0.298, 0.470, 0.514, 0.222, 0.084, 0.080, 3.4, 2.7), (0.302, 0.470, 0.514, 0.224, 0.087, 0.084, 3.4, 2.6)]
    ring = max(10, d.ring)
    parts = [body(pod, ring, _n(26, d, 7), PAINT, caps=(True, False)), body(lip, ring, 2, CARBON, caps=(False, False))]
    hole = body(inlet, ring, 2, HOLE, caps=(True, False))
    parts.append(hole._replace(normals=-hole.normals, triangles=hole.triangles[:, ::-1]))
    return join(parts)


def cockpit(d: Detail) -> Solid:
    """Opening, headrest, seat, wheel, driver, and the halo over them."""
    n = max(8, d.ring // 2)
    parts = [body([(-0.28, 0, 0.615, 0.20, 0.022, 0.02, 3, 3), (0.05, 0, 0.622, 0.225, 0.020, 0.02, 3.4, 3), (0.42, 0, 0.640, 0.215, 0.015, 0.02, 3, 3),
                   (0.60, 0, 0.646, 0.14, 0.008, 0.01, 2.4, 3)], n * 2, _n(9, d), HOLE),
             body([(-0.30, 0, 0.66, 0.19, 0.080, 0.07, 3, 3), (-0.12, 0, 0.66, 0.205, 0.070, 0.07, 3, 3)], n, 3, CLOTH)]   # headrest
    parts += helmet(d)
    for side in (-1, 1):  # the padded rim of the opening, and shoulders
        parts.append(rod([(side * 0.215, 0.645, -0.25), (side * 0.240, 0.652, 0.05), (side * 0.225, 0.660, 0.36), (side * 0.13, 0.668, 0.58), (0, 0.672, 0.64)],
                         0.022, 0.016, 6 if d.small else 4, CARBON, chord=(0, 1, 0)))
        if d.small:
            parts += [body([(-0.18, side * 0.115, 0.60, 0.10, 0.05, 0.05, 2.2, 2), (0.02, side * 0.13, 0.60, 0.085, 0.045, 0.05, 2.2, 2)], n, 4, CLOTH),
                      rod([(side * 0.17, 0.60, 0.02), (side * 0.185, 0.585, 0.24), (side * 0.125, 0.645, 0.42)], 0.035, 0.035, 7, CLOTH)]
    parts += halo(d)
    if d.small:
        parts += [rod([(-0.17, 0.675, 0.485), (0, 0.690, 0.480), (0.17, 0.675, 0.485)], 0.055, 0.010, 6, CARBON, chord=(0, 0, 1)),   # screen before him
                  *steering_wheel()]
    return join(parts)


def helmet(d: Detail) -> list[Solid]:
    n = max(8, d.ring * 2 // 3)
    shell = [(-0.105, 0, 0.745, 0.030, 0.035, 0.040, 2, 2), (-0.085, 0, 0.745, 0.082, 0.078, 0.085, 2, 2), (-0.02, 0, 0.745, 0.122, 0.112, 0.120, 2.1, 2.2),
             (0.06, 0, 0.742, 0.124, 0.110, 0.125, 2.2, 2.4), (0.125, 0, 0.732, 0.102, 0.090, 0.115, 2.2, 2.6), (0.165, 0, 0.715, 0.060, 0.050, 0.085, 2.2, 2.6)]
    glass = [(0.060, 0, 0.752, 0.1262, 0.050, 0.032, 2.6, 2.6), (0.110, 0, 0.750, 0.1160, 0.049, 0.032, 2.6, 2.6), (0.152, 0, 0.745, 0.082, 0.042, 0.030, 2.4, 2.4)]
    return [body(shell, n, _n(12, d, 5), HELMET), body(glass, n, _n(5, d), VISOR)]


def halo(d: Detail) -> list[Solid]:
    a = np.linspace(np.radians(200), np.radians(-20), 27 if d.small else 9)
    hoop = np.column_stack([0.292 * np.cos(a), 0.855 - 0.045 * np.maximum(np.sin(a), 0), -0.02 + 0.60 * np.sin(a) * (1 - 0.10 * np.cos(a) ** 2)])
    hoop = np.vstack([(-0.255, 0.70, -0.36), hoop, (0.255, 0.70, -0.36)])
    sides = 10 if d.ring > 20 else 6 if d.small else 4
    made = [rod(hoop, 0.026, 0.042, sides, CARBON, chord=(0, 1, 0)),
            rod([(0, 0.812, 0.60), (0, 0.745, 0.72), (0, 0.640, 0.86)], 0.034, 0.014, sides, CARBON)]
    if d.small:   # the fairing on top
        made.append(rod(hoop[4:-4] + (0, 0.020, 0.012), 0.012, 0.040, 8, ACCENT, chord=(0, 1, 0)))
    return made


def steering_wheel() -> list[Solid]:
    """Turns with the front wheels; it stands around its own middle, which the shader knows."""
    rim = [(-0.135, 0.05, 0), (-0.140, -0.02, 0), (-0.105, -0.07, 0), (0.105, -0.07, 0), (0.140, -0.02, 0), (0.135, 0.05, 0)]
    made = [box((0, 0, 0), (0.20, 0.115, 0.028), CARBON, STEERING), box((0, 0.022, -0.016), (0.085, 0.046, 0.004), SCREEN, STEERING),
            rod(rim[:3], 0.016, 0.016, 6, CLOTH, STEERING, chord=(1, 0, 0)), rod(rim[3:], 0.016, 0.016, 6, CLOTH, STEERING, chord=(1, 0, 0))]
    for side in (-1, 1):   # hands
        made.append(body([(-0.05, side * 0.140, 0.0, 0.030, 0.045, 0.045, 2, 2), (0.02, side * 0.138, 0.0, 0.034, 0.048, 0.048, 2, 2),
                          (0.05, side * 0.135, 0.0, 0.020, 0.030, 0.030, 2, 2)], 8, 4, CLOTH, STEERING))
    return [moved(part, STEERING_AT) for part in made]


STEERING_AT = np.array([0.0, 0.625, 0.44])


# ---------------------------------------------------------------- floor and wings

def floor(d: Detail) -> Solid:
    """A flat plate cut in at the tyres, its raised edges, the fences at the front and the diffuser at the back."""
    half = [(0.98, 0.30), (0.86, 0.50), (0.66, 0.66), (0.40, 0.765), (0.05, 0.80), (-1.00, 0.80), (-1.30, 0.775), (-1.46, 0.66), (-1.52, 0.585), (-1.72, 0.575)]
    outline = np.array([(x, z) for z, x in half] + [(-x, z) for z, x in half[::-1]])
    level = lambda z: 0.095 + 0.14 * np.clip((z - 0.35) / 0.63, 0, 1) ** 1.6   # it rises towards the fences
    ring = lambda up: np.column_stack([outline[:, 0], level(outline[:, 1]) + up, outline[:, 1]])
    parts = [flat_edges(np.array([ring(-0.022), ring(0.0)]), CARBON),
             box((0, 0.055, -0.45), (0.30, 0.045, 2.75), CARBON)]              # plank
    parts += diffuser(d)
    for side in (-1, 1):
        edge = [(side * 0.800, 0.115, 0.02), (side * 0.812, 0.135, -0.45), (side * 0.806, 0.140, -0.95), (side * 0.770, 0.150, -1.28)]
        if d.small:
            parts.append(rod(edge, 0.004, 0.030, 6, CARBON, chord=(1, 0, 0)))
            for k, (x, back, high) in enumerate(((0.36, 0.25, 0.20), (0.48, 0.12, 0.205), (0.60, 0.0, 0.20), (0.70, -0.12, 0.185))):  # fences
                parts.append(plate([(0.92 - 0.12 * k, 0.05), (0.98 - 0.13 * k, high), (0.62 - 0.12 * k, high - 0.03), (back, 0.09), (back, 0.05)][::-1],
                                   side * np.array([x - 0.05, x - 0.06, x, x + 0.06, x + 0.06])[::-1], 0.006, CARBON))
    return join(parts)


def diffuser(d: Detail) -> list[Solid]:
    ramp = [(-1.60, 0.075, 0.57), (-1.85, 0.115, 0.545), (-2.05, 0.200, 0.530), (-2.20, 0.300, 0.525)]
    rings = np.array([[(-w, y, z), (w, y, z), (w, y + 0.018, z), (-w, y + 0.018, z)] for z, y, w in ramp])
    made = [flat_edges(rings, CARBON)]
    if d.small:
        made += [plate([(-1.62, 0.06), (-1.62, 0.09), (-2.20, 0.305), (-2.215, 0.10)], x, 0.006, CARBON) for x in (-0.525, -0.33, -0.17, 0.17, 0.33, 0.525)]
    return made


def front_wing(d: Detail) -> Solid:
    """Four elements that wrap up into the endplates. All of it comes off with the nose."""
    span = np.array([0.0, 0.18, 0.42, 0.66, 0.84, 0.93])
    # at each span: height, z of the leading edge, chord, degrees; one block per element
    elements = [([0.118, 0.110, 0.088, 0.085, 0.095, 0.115], [2.795, 2.790, 2.735, 2.655, 2.585, 2.545], [0.20, 0.20, 0.215, 0.20, 0.165, 0.13], [2, 3, 7, 7, 5, 4]),
                ([0.150, 0.145, 0.128, 0.122, 0.122, 0.135], [2.640, 2.632, 2.545, 2.475, 2.432, 2.420], [0.13, 0.135, 0.150, 0.140, 0.115, 0.09], [10, 12, 19, 18, 13, 9]),
                ([0.185, 0.182, 0.185, 0.172, 0.158, 0.160], [2.545, 2.535, 2.425, 2.355, 2.330, 2.335], [0.105, 0.11, 0.130, 0.120, 0.095, 0.07], [14, 19, 30, 27, 19, 12]),
                ([0.215, 0.216, 0.250, 0.226, 0.190, 0.182], [2.470, 2.460, 2.330, 2.265, 2.250, 2.270], [0.085, 0.095, 0.115, 0.105, 0.08, 0.055], [18, 26, 40, 36, 25, 15])]
    if not d.small:
        elements = elements[::2]
    parts = []
    for k, (y, z, chord, tip) in enumerate(elements):
        for side in (-1, 1):
            rows = np.column_stack([side * span, y, z, chord, tip, np.zeros(6)])
            parts.append(wing(rows, d.foil, _n(13, d, 4), PAINT if k == 0 else CARBON if k == 1 else ACCENT if k == 3 else PAINT, NOSE, 0.11, 0.09))
    for side in (-1, 1):
        parts.append(endplate(side))
        if d.small:
            parts += [box((side * 0.42, 0.155, 2.52), (0.006, 0.05, 0.16), CARBON, NOSE), box((side * 0.70, 0.150, 2.45), (0.006, 0.05, 0.16), CARBON, NOSE),
                      rod([(side * 0.962, 0.21, 2.44), (side * 0.972, 0.18, 2.32), (side * 0.968, 0.15, 2.18)], 0.003, 0.030, 6, CARBON, NOSE, chord=(0, 1, 0))]
    return join(parts)


def endplate(side: int) -> Solid:
    corners = [(2.57, 0.075), (2.50, 0.20), (2.36, 0.285), (2.18, 0.300), (2.12, 0.23), (2.13, 0.075)]
    lean = np.array([0.945, 0.955, 0.965, 0.972, 0.985, 0.985])
    return plate(corners[::-1], side * lean[::-1], 0.010, ACCENT, NOSE)


REAR_SPAN = ((0.00, 0.0), (0.22, 0.0), (0.38, 0.0), (0.455, -10), (0.492, -45), (0.502, -86))  # x, and how far the section leans
FLAP_AT, FLAP_TIP = np.array([0.0, 0.893, -2.615]), 38.0  # its leading edge, about which the open flap turns


def rear_wing(d: Detail) -> Solid:
    """Main plane that rolls over into the endplates, the flap that DRS opens, beam wing and pylon."""
    parts = []
    for side in (-1, 1):
        x, lean = np.array(REAR_SPAN).T
        y = np.array([0.785, 0.792, 0.812, 0.820, 0.800, 0.765])
        z = np.array([-2.360, -2.362, -2.375, -2.385, -2.375, -2.350])
        chord, tip = np.array([0.25, 0.25, 0.235, 0.24, 0.29, 0.35]), np.array([10, 10, 9, 8, 4, 0])
        rows = np.column_stack([side * x, y, z, chord, tip, side * lean])
        parts.append(wing(rows, d.foil, _n(16, d, 5), PAINT, thick=0.09, camber=0.085))
        flap = np.column_stack([side * np.array([0, 0.2, 0.47]), np.full(3, FLAP_AT[1]), np.full(3, FLAP_AT[2]), [0.165, 0.165, 0.155],
                                np.full(3, FLAP_TIP), np.zeros(3)])
        parts.append(wing(flap, d.foil, _n(5, d, 3), ACCENT, FLAP, 0.09, 0.07))
        parts.append(plate([(-2.345, 0.775), (-2.40, 0.55), (-2.44, 0.36), (-2.72, 0.33), (-2.735, 0.55), (-2.79, 0.80), (-2.775, 0.955), (-2.62, 0.90)],
                           side * np.array([0.502, 0.500, 0.470, 0.470, 0.500, 0.505, 0.500, 0.504]), 0.012, PAINT))
        beam = [[side * x, y, z, 0.145, 22, 0] for x, y, z in ((0, 0.345, -2.40), (0.2, 0.352, -2.40), (0.47, 0.405, -2.43))]
        parts.append(wing(beam, d.foil, _n(6, d, 3), CARBON))
        if d.small:
            parts.append(plate([(-2.735, 0.42), (-2.742, 0.42), (-2.785, 0.76), (-2.778, 0.76)], side * 0.507, 0.010, TAIL_LED))
    if d.small:
        parts += [rod([(0, 0.44, -2.40), (0, 0.60, -2.36), (0, 0.80, -2.33), (0, 0.845, -2.40), (0, 0.80, -2.46)], 0.040, 0.007, 6, CARBON),
                  body([(-2.66, 0, 0.905, 0.016, 0.022, 0.03, 2, 2), (-2.45, 0, 0.850, 0.020, 0.030, 0.03, 2, 2), (-2.38, 0, 0.838, 0.010, 0.012, 0.012, 2, 2)], 8, 5, CARBON)]
    return join(parts + tail(d))


def tail(d: Detail) -> list[Solid]:
    """The crash structure with the rain light."""
    n = max(8, d.ring // 2)
    return [body([(-2.75, 0, 0.305, 0.048, 0.055, 0.045, 4, 4), (-2.50, 0, 0.310, 0.060, 0.060, 0.055, 4, 4), (-2.0, 0, 0.31, 0.10, 0.09, 0.09, 4, 4)], n, _n(5, d), CARBON),
            box((0, 0.308, -2.755), (0.062, 0.072, 0.014), RAIN_LIGHT)]


# ---------------------------------------------------------------- small things

def details(d: Detail) -> Solid:
    parts = arms(d)
    if d.small:
        for side in (-1, 1):
            parts += mirror(side, d)
            parts += [rod([(side * 0.33, 0.62, 0.30), (side * 0.40, 0.645, 0.22), (side * 0.52, 0.635, 0.10)], 0.030, 0.004, 6, CARBON),
                      rod([(side * 0.10, 0.44, 2.05), (side * 0.10, 0.52, 2.0)], 0.02, 0.006, 6, CARBON, NOSE)]
        parts += [body([(-0.36, 0, 1.035, 0.022, 0.020, 0.030, 2.6, 2.6), (-0.28, 0, 1.035, 0.045, 0.026, 0.026, 3, 3), (-0.20, 0, 1.030, 0.040, 0.022, 0.022, 3, 3)], 10, 4, CAMERA),
                  rod([(0, 0.98, -0.29), (0, 1.02, -0.29)], 0.03, 0.012, 6, CARBON),
                  rod([(0, 0.62, 1.10), (0, 0.76, 1.09)], 0.008, 0.002, 4, CARBON), rod([(0.03, 0.60, 1.62), (0.03, 0.72, 1.61)], 0.006, 0.003, 4, METAL)]
    return join(parts)


def mirror(side: int, d: Detail) -> list[Solid]:
    at = (side * 0.555, 0.735, 0.40)
    shell = body([(-0.04, 0, 0, 0.080, 0.040, 0.040, 4, 4), (0.005, 0, 0, 0.078, 0.038, 0.038, 3.4, 3.4), (0.045, 0, 0, 0.040, 0.018, 0.018, 2.4, 2.4)], 14, 5, ACCENT)
    return [moved(shell, at), moved(box((0, 0, -0.041), (0.142, 0.064, 0.003), VISOR), at),
            rod([(side * 0.300, 0.625, 0.44), (side * 0.40, 0.690, 0.42), (side * 0.49, 0.730, 0.40)], 0.022, 0.005, 6, CARBON),
            rod([(side * 0.56, 0.690, 0.40), (side * 0.55, 0.60, 0.26)], 0.018, 0.004, 6, CARBON)]


def arms(d: Detail) -> list[Solid]:
    """Wishbones, push and pull rods, track rods and drive shafts."""
    made, sides = [], 6 if d.small else 3
    front, rear = 1 - FRONT_WIDE_M - 0.015, 1 - REAR_WIDE_M - 0.015
    lines = [((0.17, 0.50, 1.98), (front, 0.525, FRONT_Z + 0.02), 0.032), ((0.20, 0.545, 1.36), (front, 0.525, FRONT_Z - 0.02), 0.034),
             ((0.13, 0.285, 1.94), (front, 0.225, FRONT_Z + 0.02), 0.030), ((0.17, 0.270, 1.30), (front, 0.225, FRONT_Z - 0.02), 0.030),
             ((0.17, 0.560, 1.60), (front, 0.260, FRONT_Z), 0.022), ((0.16, 0.42, 1.91), (front, 0.42, FRONT_Z + 0.13), 0.018),
             ((0.14, 0.46, -1.58), (rear, 0.52, REAR_Z + 0.02), 0.032), ((0.10, 0.45, -2.15), (rear, 0.52, REAR_Z - 0.02), 0.030),
             ((0.20, 0.20, -1.46), (rear, 0.225, REAR_Z + 0.02), 0.032), ((0.12, 0.22, -2.18), (rear, 0.225, REAR_Z - 0.02), 0.030),
             ((0.12, 0.33, REAR_Z), (rear, 0.36, REAR_Z), 0.030), ((0.17, 0.22, -1.66), (rear, 0.50, REAR_Z + 0.01), 0.018)]
    for inner, outer, chord in lines if d.small else lines[:4] + lines[6:10]:
        for side in (-1, 1):
            made.append(rod([np.array(inner) * (side, 1, 1), np.array(outer) * (side, 1, 1)], chord, max(0.009, chord * 0.32), sides, CARBON))
    return made


# ---------------------------------------------------------------- wheels

def wheel(d: Detail, wide: float, part: int = 0) -> Solid:
    """Around its own middle, with the outside of the car to the right: tyre, cover and the brake duct inside."""
    w, r, rim = wide / 2, WHEEL_RADIUS_M, RIM_RADIUS_M
    tyre = [(-w + 0.012, rim), (-w - 0.000, rim + 0.030), (-w + 0.002, r - 0.055), (-w + 0.012, r - 0.022), (-w + 0.034, r - 0.004), (-w + 0.07, r),
            (w - 0.07, r), (w - 0.034, r - 0.004), (w - 0.012, r - 0.022), (w - 0.002, r - 0.055), (w + 0.000, rim + 0.030), (w - 0.012, rim)]
    cover = [(w - 0.012, rim), (w - 0.006, rim - 0.006), (w - 0.012, rim - 0.018), (w - 0.012, rim - 0.018), (w - 0.026, rim - 0.030), (w - 0.020, 0.13), (w - 0.022, 0.075),
             (w - 0.040, 0.058), (w - 0.040, 0.058), (w - 0.042, 0.040), (w - 0.042, 0.040), (w - 0.012, 0.034), (w - 0.012, 0.034), (w - 0.012, 0.0)]
    inside = [(-w + 0.055, 0.0), (-w + 0.055, 0.165), (-w + 0.055, 0.165), (-w + 0.055, 0.205), (-w + 0.055, 0.205), (-w + 0.010, rim - 0.004), (-w + 0.012, rim)]
    if not d.small:
        tyre, cover, inside = tyre[::3] + tyre[-1:], [cover[0], cover[5], cover[-1]], [inside[0], inside[-1]]
    made = [turned(tyre, d.wheel, TYRE, part), turned(cover, d.wheel, RIM, part)]
    if d.small:
        made += [turned(inside[:2], d.wheel, CARBON, part), turned(inside[2:4], d.wheel, GLOW, part), turned(inside[4:], d.wheel, RIM, part)]
    else:
        made.append(turned(inside, d.wheel, CARBON, part))
    return join(made)


def hub(d: Detail, wide: float, part: int = 0) -> Solid | None:
    """What does not turn with a wheel: the brake duct towards the car and, in front, the winglet over the tyre."""
    if not d.small:
        return None
    w = wide / 2
    made = [body([(-0.12, -w + 0.01, 0.0, 0.035, 0.13, 0.13, 3, 3), (0.0, -w + 0.0, 0.0, 0.045, 0.17, 0.17, 2.4, 2.4), (0.17, -w - 0.01, 0.02, 0.030, 0.11, 0.09, 3, 3)], 12, 4, CARBON, part)]
    if part in (HUB, HUB + 1):
        a = np.radians(np.linspace(128, 62, 7))
        reach = np.column_stack([np.full(7, -w * 0.72), 0.395 * np.sin(a), 0.395 * np.cos(a)])
        made += [rod(reach, 0.055, 0.004, 6, CARBON, part, chord=(1, 0, 0)), rod([(-w - 0.02, 0.10, 0.12), (-w - 0.035, 0.28, 0.12), (-w * 0.85, 0.385, 0.10)], 0.030, 0.004, 6, CARBON, part)]
    return join(made)


def hubs() -> np.ndarray:
    """(4, 3) middles of the wheels: front left, front right, rear left, rear right."""
    return np.array([(side * (1 - wide / 2), WHEEL_RADIUS_M, z) for wide, z in ((FRONT_WIDE_M, FRONT_Z), (REAR_WIDE_M, REAR_Z)) for side in (-1, 1)])


def shell(d: Detail) -> Solid:
    """Everything but the wheels."""
    pod = sidepod(d)
    return join([hull(d), engine_cover(d), pod, mirrored(pod), cockpit(d), floor(d), front_wing(d), rear_wing(d), details(d)])


def running_gear(d: Detail) -> Solid:
    """The four wheels and their hubs, each around its own middle; the part says which one it is."""
    made = []
    for k, wide in enumerate((FRONT_WIDE_M, FRONT_WIDE_M, REAR_WIDE_M, REAR_WIDE_M)):
        turn = mirrored if k % 2 == 0 else (lambda part: part)
        made.append(turn(wheel(d, wide, WHEEL + k)))
        still = hub(d, wide, HUB + k if k < 2 else 10 + k - 2)
        if still is not None:
            made.append(turn(still))
    return join(made)
