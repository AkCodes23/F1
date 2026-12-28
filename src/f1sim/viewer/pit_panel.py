"""The stop of the followed car at the right, as long as it is in the pit lane: the clock of the stop, the time in the lane, what is on every
wheel, the tyres that come off and go on, the places it costs, and the lamp that says whether the car may go. pit_clock.py knows all that."""
from __future__ import annotations

from f1sim.race.pit_crew import LONGEST_CLEAN_S

from . import car_panel, style
from .pages import COMPOUND_NAMES
from .pit_clock import BARE, GONE, OLD, THROUGH, TIGHT, Stop, wheels_of, words
from .widgets import Label, Panel, Shape

WIDTH, GAP = car_panel.WIDTH, 12.0
HEIGHT, MIDDLE = 372.0, WIDTH / 2
CLOCK_Y, CAPTION_Y, CAR_Y, TYRES_Y, PLACES_Y, WORDS_Y, WORDS_H = 68.0, 106.0, 128.0, 282.0, 313.0, 332.0, 40.0
WHEELS = ((-36, 18, 17, 32), (36, 18, 17, 32), (-36, 84, 20, 36), (36, 84, 20, 36))    # middle across, top, width, height; as in race/pit_crew.py
BODY = (0.25, 0.27, 0.33, 1.0)
GROUNDS = {"red": (style.RED, style.PAPER), "green": (style.GREEN, style.DARK_TEXT), "amber": (style.AMBER, style.DARK_TEXT),
           "": (style.FAINT, style.PAPER)}


class PitPanel(Panel):
    def __init__(self):
        super().__init__("pit stop", (1, 0), (-WIDTH - style.EDGE, 0), (WIDTH, HEIGHT))
        Shape().rect(0, 0, *self.size, style.INK, style.RADIUS).rect(0, CAR_Y - 6, WIDTH, 1, style.FAINT).node(self.root).setBin("fixed", self.layer - 1)
        Label(self.root, style.PAD, 19, 15, "PIT STOP", style.MUTED)
        self.lap = Label(self.root, WIDTH - style.PAD, 19, 15, "", style.MUTED, align="right")
        self.clock = Label(self.root, style.PAD, CLOCK_Y, 62, "", face="figures", width=128)
        Label(self.root, style.PAD, CAPTION_Y, 14, "STANDING", style.MUTED)
        self.lane = Label(self.root, WIDTH - style.PAD, CLOCK_Y + 9, 28, "", face="figures", align="right", width=84)
        Label(self.root, WIDTH - style.PAD, CAPTION_Y, 14, "PIT LANE", style.MUTED, align="right")
        self.car, self.sets, self.line = (self.root.attachNewNode(name) for name in ("wheels", "tyres", "words"))
        self.took = [Label(self.root, MIDDLE + (1 if x > 0 else -1) * 56, CAR_Y + y + h / 2, 18, "", face="figures", align="left" if x > 0 else "right")
                     for x, y, _, h in WHEELS]
        self.places = Label(self.root, MIDDLE, PLACES_Y, 17, "", align="center", width=WIDTH - 2 * style.PAD)
        self._wheels = self._sets = self._words = None
        self.visible = False

    def place(self, beside: float, top: float) -> None:
        """`beside`: dp that other panels take from the right edge."""
        offset = (-WIDTH - style.EDGE - beside, top)
        if offset != self.offset:
            self.offset = offset
            self.arrange()

    def show(self, stop: Stop | None) -> None:
        self.visible = stop is not None
        if stop is None:
            return
        self.lap.set(f"LAP {stop.lap}")
        slow = stop.stand > LONGEST_CLEAN_S
        self.clock.set("-" if stop.phase == THROUGH else f"{stop.stand:.1f}", style.AMBER if slow else style.GREEN if stop.phase == GONE else style.PAPER)
        self.lane.set(f"{stop.lane:.1f}")
        self._show_wheels(stop)
        self._show_sets(stop)
        came, now = stop.places or (0, 0)
        self.places.set("" if not came else f"P{came}" if came == now else f"Came in P{came}, now P{now}")
        said = words(stop)
        if said != self._words:
            self._words, (kind, text) = said, said
            self.line.getChildren().detach()
            ground, ink = GROUNDS[kind]
            Shape().rect(6, WORDS_Y - 4, WIDTH - 12, WORDS_H - 2, ground, 5).node(self.line)
            Label(self.line, MIDDLE, WORDS_Y + WORDS_H / 2 - 5, 18, text, ink, "bold", "center", width=WIDTH - 2 * style.PAD)

    def _show_wheels(self, stop: Stop) -> None:
        """The car from above on its four wheels, each in the colour of the tyre that is on it. A wheel that is done says how long it took."""
        wheels = wheels_of(stop)
        look = wheels, stop.old, stop.new
        if look == self._wheels:
            return
        self._wheels = look
        self.car.getChildren().detach()
        shape = Shape()
        for x, y, w, h in WHEELS:
            shape.rect(MIDDLE + min(x, 0), CAR_Y + y + h / 2 - 2, abs(x), 4, BODY)
        nose = [(-4, 4), (4, 4), (11, 52), (17, 66), (17, 92), (8, 124), (-8, 124), (-17, 92), (-17, 66), (-11, 52)]
        shape.polygon([(MIDDLE + x, CAR_Y + y) for x, y in nose], BODY)
        shape.rect(MIDDLE - 34, CAR_Y + 2, 68, 8, BODY, 3).rect(MIDDLE - 25, CAR_Y + 126, 50, 7, BODY, 2)
        for (on, took), (x, y, w, h), label in zip(wheels, WHEELS, self.took):
            left, top = MIDDLE + x - w / 2, CAR_Y + y
            if on == BARE:
                shape.rect(left + w / 2 - 3, top + h / 2 - 5, 6, 10, style.MUTED, 2)
            else:
                shape.rect(left, top, w, h, tyre(stop.old if on == OLD else stop.new)[1], 4)
            label.set(f"{took:.1f}" if on == TIGHT else "", style.GREEN)
        shape.node(self.car)

    def _show_sets(self, stop: Stop) -> None:
        look = stop.old, stop.new, stop.age
        if look == self._sets:
            return
        self._sets = look
        self.sets.getChildren().detach()
        shape, y = Shape(), TYRES_Y
        old, new = stop.old, stop.new
        laps = f"{stop.age} lap{'' if stop.age == 1 else 's'}"
        for x, kind, text in ((style.PAD + 13, old, laps), (MIDDLE + 38, new, "new")) if new >= 0 else ((MIDDLE - 30, old, laps),):
            letter, tint = tyre(kind)
            shape.disc(x, y, 13, (0.06, 0.06, 0.07, 1.0)).ring(x, y, 13, 10, tint)
            Label(self.sets, x, y, 15, letter, tint, "bold", "center")
            Label(self.sets, x + 20, y, 16, text, style.MUTED)
        if new >= 0:
            shape.rect(MIDDLE - 16, y - 1, 22, 2, style.MUTED).polygon([(MIDDLE + 6, y - 6), (MIDDLE + 14, y), (MIDDLE + 6, y + 6)], style.MUTED)
        shape.node(self.sets).setBin("fixed", self.layer - 1)


def tyre(kind: int) -> tuple[str, tuple]:
    """(letter, colour) of a compound."""
    return style.TYRES[COMPOUND_NAMES[kind]] if kind >= 0 else ("", style.MUTED)
