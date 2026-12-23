"""What the person at the keyboard or the gamepad asks of the car. No graphics library here."""
from __future__ import annotations

KEYS = {"left": ("a", "left arrow"), "right": ("d", "right arrow"),
        "throttle": ("w", "up arrow"), "brake": ("s", "down arrow", "space")}
STICK, GAS_PEDAL, BRAKE_PEDAL = "gamepad left stick x", "gamepad right trigger", "gamepad left trigger"
DEAD = 0.08     # of a stick or trigger: many do not rest at exactly zero [E]


def keys_held(held) -> set[str]:
    """Which of left, right, throttle and brake are pressed. `held`: ursina's table of keys."""
    return {name for name, keys in KEYS.items() if any(held[key] for key in keys)}


def gamepad_axes(held) -> tuple[float, float] | None:
    """(steering, + to the left; pedal, + throttle) of a gamepad, or None while nobody touches it."""
    steer, pedal = (value if abs(value) > DEAD else 0.0 for value in (-held[STICK], held[GAS_PEDAL] - held[BRAKE_PEDAL]))
    return (float(steer), float(pedal)) if steer or pedal else None
