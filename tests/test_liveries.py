"""Invented teams that can be told apart, also with red-green colour blindness."""
from itertools import combinations

import numpy as np
import pytest

from f1sim.viewer.liveries import LIVERIES, PATTERNS, Livery, line_up

REAL = ("ferrari", "mercedes", "mclaren", "red bull", "redbull", "alpine", "aston", "williams", "haas", "sauber", "audi",
        "cadillac", "racing bulls", "alphatauri", "renault", "lotus", "brabham", "tyrrell", "jordan", "benetton", "honda", "ford")
# Linear RGB as seen without the red (protan) or green (deutan) receptors, Vienot et al. 1999.
SIGHT = {"normal": np.eye(3),
         "protan": np.array([[0.11238, 0.88762, 0], [0.11238, 0.88762, 0], [0.00401, -0.00401, 1]]),
         "deutan": np.array([[0.29275, 0.70725, 0], [0.29275, 0.70725, 0], [-0.02234, 0.02234, 1]])}
TO_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])


def linear(rgb):
    c = np.array(rgb) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lab(rgb, sight):
    t = TO_XYZ @ np.clip(SIGHT[sight] @ linear(rgb), 0, 1) / [0.9505, 1.0, 1.089]
    f = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def contrast(a, b):
    low, high = sorted(TO_XYZ[1] @ linear(c) for c in (a, b))
    return (high + 0.05) / (low + 0.05)


def test_there_are_eleven_teams_with_their_own_names_codes_and_numbers():
    assert len(LIVERIES) == 11
    assert len({v.team for v in LIVERIES}) == len({v.code for v in LIVERIES}) == 11
    numbers = [n for v in LIVERIES for n in v.numbers]
    assert len(set(numbers)) == 22 and all(1 <= n <= 99 for n in numbers)


def test_no_team_carries_a_real_name():
    assert not [v.team for v in LIVERIES for name in REAL if name in v.team.lower()]


@pytest.mark.parametrize("sight, least", [("normal", 25), ("protan", 12), ("deutan", 12)])
def test_body_colours_can_be_told_apart(sight, least):
    """CIE 1976 difference; about 2 is the smallest that is visible side by side."""
    close = {(a.team, b.team): d for a, b in combinations(LIVERIES, 2)
             if (d := np.linalg.norm(lab(a.body, sight) - lab(b.body, sight))) < least}
    assert not close


def test_numbers_are_readable_on_the_car():
    assert min(contrast(v.text, v.body) for v in LIVERIES) >= 4.5


def test_a_field_gets_two_cars_per_team_and_keeps_given_names():
    field = line_up(22)
    assert len({e["name"] for e in field}) == 22
    assert [e["team"] for e in field[:11]] == [e["team"] for e in field[11:]]
    assert not field[0]["second"] and field[11]["second"]
    assert [e["name"] for e in line_up(2, ["You", "expert"])] == ["You", "expert"]


def test_a_wrong_livery_is_refused():
    good = LIVERIES[0]
    with pytest.raises(ValueError, match="pattern"):
        Livery(good.team, good.code, good.body, good.accent, good.text, "dragon", good.numbers)
    assert all(v.pattern in PATTERNS for v in LIVERIES)
