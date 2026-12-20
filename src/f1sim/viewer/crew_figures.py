"""People from stances: a skeleton whose elbows and knees bend, and a body of rounded limbs round it. Pure numpy."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .crew_motion import CREW, FACE, HIP, LEAN, LEFT, RIGHT, X, Z

ARM_M, LEG_M = (0.29, 0.30), (0.44, 0.42)   # upper and lower, of a person of 1.78 m
ANKLE_M, TRUNK_M, SHOULDER_M, HIP_M = 0.09, 0.50, 0.19, 0.10
SIDES = 6
LIGHT = np.array([0.35, 0.85, -0.40]) / np.linalg.norm([0.35, 0.85, -0.40])
DARK = (0.06, 0.06, 0.07)
GUN, STEEL, RED = (0.16, 0.16, 0.18), (0.62, 0.64, 0.67), (0.80, 0.08, 0.07)


def skeleton(stances: np.ndarray, walked: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Joints in metres: (N, 3), or (N, 2, 3) for those that everybody has on the left and on the right."""
    n, face, lean = len(stances), stances[:, FACE], stances[:, LEAN]
    ahead = np.column_stack([np.sin(face), np.zeros(n), np.cos(face)])
    right = np.column_stack([np.cos(face), np.zeros(n), -np.sin(face)])
    up = np.array([0.0, 1.0, 0.0])
    side = np.array([-1.0, 1.0])[None, :, None]
    pelvis = np.column_stack([stances[:, X], stances[:, HIP], stances[:, Z]])
    trunk = np.cos(lean)[:, None] * up + np.sin(lean)[:, None] * ahead
    chest = pelvis + TRUNK_M * trunk
    shoulder, hip = chest[:, None] + side * SHOULDER_M * right[:, None], pelvis[:, None] + side * HIP_M * right[:, None]
    hand = np.stack([stances[:, LEFT], stances[:, RIGHT]], axis=1)
    elbow, hand = _bend(shoulder, hand, ARM_M, -up - 0.4 * ahead[:, None] + 0.5 * side * right[:, None])
    foot = _feet(stances, pelvis, ahead, right, side, walked)
    knee, ankle = _bend(hip, foot, LEG_M, ahead[:, None] + 0.15 * up)
    return {"pelvis": pelvis, "chest": chest, "shoulder": shoulder, "elbow": elbow, "hand": hand, "hip": hip, "knee": knee,
            "ankle": ankle, "toe": ankle + 0.17 * ahead[:, None] + (0, -0.035, 0), "neck": chest + 0.10 * trunk,
            "head": chest + 0.21 * trunk + 0.03 * ahead, "ahead": ahead, "right": right}


def _feet(stances, pelvis, ahead, right, side, walked) -> np.ndarray:
    """Under the hips when standing, one in front and one behind when kneeling, and in turn while walking."""
    low = np.clip((0.93 - stances[:, HIP]) / 0.43, 0, 1)[:, None, None]
    stride = np.zeros((len(stances), 2)) if walked is None else 0.28 * np.sin(walked[:, None] * 4.2 + np.array([0.0, np.pi]))
    reach = low * np.array([0.30, -0.42])[None, :, None] + stride[..., None]
    ground = pelvis[:, None] * (1, 0, 1) + side * (HIP_M + 0.04) * right[:, None] + reach * ahead[:, None]
    ground[..., 1] = ANKLE_M
    if walked is not None:
        ground[..., 1] += 0.08 * np.clip(np.cos(walked[:, None] * 4.2 + np.array([0.0, np.pi])), 0, 1) * (np.abs(stride).max() > 0)
    return ground


def _bend(start, end, lengths, pole) -> tuple[np.ndarray, np.ndarray]:
    """The joint between two bones, bent towards `pole`, and the end: nearer than asked where the bones are too short."""
    a, b = lengths
    to = end - start
    far = np.linalg.norm(to, axis=-1, keepdims=True)
    along = to / np.maximum(far, 1e-9)
    far = np.clip(far, abs(a - b) + 0.02, a + b - 1e-4)
    share = (a * a - b * b + far * far) / (2 * far)
    pole = pole - (pole * along).sum(axis=-1, keepdims=True) * along
    pole = pole / np.maximum(np.linalg.norm(pole, axis=-1, keepdims=True), 1e-9)
    return start + share * along + np.sqrt(np.maximum(a * a - share * share, 0.0)) * pole, start + far * along


@lru_cache(maxsize=1)
def _capsule() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(place along the limb 0 or 1, outward direction (side, front, along)) per vertex, and triangles."""
    angles = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
    rows = [(0, -np.pi / 2), (0, -np.pi / 5), (0, 0.0), (1, 0.0), (1, np.pi / 5), (1, np.pi / 2)]
    place = np.repeat([end for end, _ in rows], SIDES).astype(float)
    way = np.vstack([np.column_stack([np.cos(b) * np.cos(angles), np.cos(b) * np.sin(angles), np.full(SIDES, np.sin(b))]) for _, b in rows])
    i, j = np.arange(SIDES), (np.arange(SIDES) + 1) % SIDES
    faces = [np.column_stack([k * SIDES + a, k * SIDES + b, (k + 1) * SIDES + c]) for k in range(5) for a, b, c in ((i, j, i), (j, j, i))]
    for k in range(5):
        faces[2 * k + 1] = np.column_stack([k * SIDES + j, (k + 1) * SIDES + j, (k + 1) * SIDES + i])
    return place, way, np.vstack(faces)


def limbs(start, end, radius, colour, across) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rounded limbs. `radius` (L, 4): sideways and forwards at the start, then at the end. `across` (L, 3): which way is sideways."""
    place, way, faces = _capsule()
    along = end - start
    along = along / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    side = across - (across * along).sum(axis=1, keepdims=True) * along
    side = side / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
    front = np.cross(side, along)
    size = radius[:, None, :2] * (1 - place[None, :, None]) + radius[:, None, 2:] * place[None, :, None]
    thick = size.min(axis=2, keepdims=True)
    middle = start[:, None] + place[None, :, None] * (end - start)[:, None]
    points = (middle + way[None, :, :1] * size[..., :1] * side[:, None] + way[None, :, 1:2] * size[..., 1:] * front[:, None]
              + way[None, :, 2:] * thick * along[:, None])
    normal = way[None, :, :1] * side[:, None] + way[None, :, 1:2] * front[:, None] + way[None, :, 2:] * along[:, None]
    glow = 0.58 + 0.50 * np.clip(normal @ LIGHT, 0, 1)
    rgba = np.ones((*glow.shape, 4))
    rgba[..., :3] = np.clip(colour[:, None] * glow[..., None], 0, 1)
    n = len(place)
    return points.reshape(-1, 3), rgba.reshape(-1, 4), (faces[None] + np.arange(len(start))[:, None, None] * n).reshape(-1, 3)


def bodies(stances: np.ndarray, body, accent, walked=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(points, colours, triangles) of the whole crew and what it holds. `body`, `accent`: the team's colours."""
    joints = skeleton(stances, walked)
    n, rows = len(stances), []
    add = lambda a, b, radius, colour, across=None: rows.append(
        (a, b, np.tile(radius, (len(a), 1)), np.tile(colour, (len(a), 1)), joints["right"] if across is None else across))
    lift = np.array((0, 0.02, 0))
    add(joints["pelvis"] - lift, joints["chest"] - 3 * lift, (0.15, 0.105, 0.185, 0.12), body)
    add(joints["chest"] - 2 * lift, joints["chest"] + lift, (0.20, 0.10, 0.17, 0.09), accent)          # shoulders
    add(joints["neck"], joints["head"], (0.055, 0.055, 0.06, 0.06), DARK)
    add(joints["head"] - 2 * lift, joints["head"] + 2 * lift, (0.112, 0.128, 0.118, 0.135), accent)     # helmet
    visor = joints["head"] + 0.062 * joints["ahead"]
    add(visor - 0.055 * joints["right"], visor + 0.055 * joints["right"], (0.045, 0.083, 0.045, 0.083), DARK, np.tile((0.0, 1.0, 0.0), (n, 1)))
    for k in (0, 1):
        j = {name: joints[name][:, k] for name in ("shoulder", "elbow", "hand", "hip", "knee", "ankle", "toe")}
        add(j["shoulder"], j["elbow"], (0.062, 0.062, 0.048, 0.048), body)
        add(j["elbow"], j["hand"], (0.048, 0.048, 0.038, 0.038), body)
        add(j["hand"], j["hand"] + 0.05 * joints["ahead"], (0.045, 0.045, 0.038, 0.038), DARK)
        add(j["hip"], j["knee"], (0.088, 0.092, 0.062, 0.064), body)
        add(j["knee"], j["ankle"], (0.062, 0.064, 0.045, 0.048), body)
        add(j["ankle"], j["toe"], (0.046, 0.05, 0.042, 0.035), DARK)
    rows += _tools(joints["hand"])
    return limbs(*(np.vstack(parts) for parts in zip(*rows)))


def _tools(hand: np.ndarray) -> list[tuple]:
    """Wheel guns, both jacks and the extinguisher, held in the hands."""
    rows, role = [], {name: [k for k, p in enumerate(CREW) if p.role == name] for name in {p.role for p in CREW}}
    up = np.array([[0.0, 1.0, 0.0]])
    add = lambda a, b, thick, colour: rows.append((np.atleast_2d(a), np.atleast_2d(b), np.full((1, 4), thick), np.array([colour]), up))
    for k in role["gun"]:
        grip, side = hand[k, 1], CREW[k].side      # the right hand never lets go
        add(grip + (side * 0.10, 0.03, 0), grip + (-side * 0.22, 0.05, 0), 0.055, GUN)
        add(grip + (-side * 0.22, 0.05, 0), grip + (-side * 0.36, 0.05, 0), 0.035, STEEL)
    for name, foot in (("front jack", (0.0, 0.10, 2.75)), ("rear jack", (0.0, 0.12, -2.80))):
        for k in role[name]:
            grip = hand[k].mean(axis=0)
            add(hand[k, 0], hand[k, 1], 0.022, STEEL)
            near = np.linalg.norm(grip[[0, 2]] - np.array(foot)[[0, 2]]) < 1.1
            low = np.array(foot) if near else np.array((grip[0], 0.10, grip[2] - 0.5 * np.sign(grip[2])))
            add(grip, low, 0.028, STEEL)
            add(low + (-0.22, 0, 0), low + (0.22, 0, 0), 0.05, RED)
    for k in role["extinguisher"]:
        grip = hand[k].mean(axis=0)
        add(grip + (0, -0.45, 0), grip + (0, -0.08, 0), 0.085, RED)
    return rows
