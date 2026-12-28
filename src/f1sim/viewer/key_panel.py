"""The keys for driving on the right wall while a person drives. The four that are held light up as they are pressed."""
from __future__ import annotations

from . import car_panel, style
from .driving import KEYS as HELD
from .keys import driving_keys
from .widgets import Label, Panel, Shape

WIDTH, GAP = car_panel.WIDTH, 12.0
CAP, CAP_GAP, ROW_H, KEY_W = 44.0, 6.0, 25.0, 74.0
HEAD_H, CAPS_H = 34.0, 2 * CAP + CAP_GAP + 18.0
PLACES = {"throttle": (0, 0), "left": (-1, 1), "brake": (0, 1), "right": (1, 1)}   # as they lie on the keyboard
WORDS = {"throttle": "gas", "brake": "brake", "left": "left", "right": "right"}
LIT = {"throttle": style.GREEN, "brake": style.RED, "left": style.PAPER, "right": style.PAPER}


class KeyPanel(Panel):
    def __init__(self, view, top: float):
        rows = driving_keys(view)
        super().__init__("driving keys", (1, 0), (-WIDTH - style.EDGE, top), (WIDTH, HEAD_H + CAPS_H + len(rows) * ROW_H + 10))
        ground = Shape().rect(0, 0, *self.size, style.INK, style.RADIUS)
        Label(self.root, style.PAD, 19, 15, "YOUR KEYS", style.MUTED)
        self.caps, self.names = {}, {}
        for name, (across, down) in PLACES.items():
            x, y = WIDTH / 2 + across * (CAP + CAP_GAP), HEAD_H + (down + 0.5) * CAP + down * CAP_GAP
            ground.rect(x - CAP / 2, y - CAP / 2, CAP, CAP, style.FAINT, 6)
            self.caps[name] = Shape().rect(x - CAP / 2, y - CAP / 2, CAP, CAP, LIT[name], 6).node(self.root)
            self.caps[name].hide()
            self.names[name] = (Label(self.root, x, y - 6, 20, HELD[name][0].upper(), face="bold", align="center"),
                                Label(self.root, x, y + 13, 11, WORDS[name], style.MUTED, align="center"))
        for k, (key, does) in enumerate(rows):
            y = HEAD_H + CAPS_H + (k + 0.5) * ROW_H
            Label(self.root, style.PAD, y, 16, key, style.AMBER, "bold", width=KEY_W - 8)
            Label(self.root, style.PAD + KEY_W, y, 16, does, width=WIDTH - KEY_W - 2 * style.PAD)
        ground.node(self.root).setBin("fixed", self.layer - 1)
        self.held: set[str] = set()

    def press(self, held: set[str]) -> None:
        for name in held ^ self.held:
            down = name in held
            self.caps[name].show() if down else self.caps[name].hide()
            letter, word = self.names[name]
            letter.set(letter.text, style.DARK_TEXT if down else style.PAPER)
            word.set(word.text, style.DARK_TEXT if down else style.MUTED)
        self.held = set(held)
