"""The racing line and the comparison with real laps."""
import numpy as np
import pytest

from f1sim.track.catalog import CIRCUITS, load_track
from f1sim.track.line import EDGE_MARGIN_M, _boxed_minimum, line_through, racing_line


def test_boxed_minimum_matches_a_general_solver():
    from scipy.optimize import minimize
    from scipy.sparse import csr_matrix
    rng = np.random.default_rng(0)
    m = rng.normal(size=(8, 8))
    h, g = m @ m.T + 0.1 * np.eye(8), rng.normal(size=8) * 5
    low, high = np.full(8, -0.5), np.full(8, 0.8)
    other = minimize(lambda x: 0.5 * x @ h @ x + g @ x, np.zeros(8), jac=lambda x: h @ x + g, bounds=list(zip(low, high)),
                     options={"ftol": 1e-15, "gtol": 1e-10})
    assert _boxed_minimum(csr_matrix(h), g, low, high) == pytest.approx(other.x, abs=1e-4)


@pytest.mark.parametrize("name", list(CIRCUITS))
def test_line_is_inside_the_track_smoother_and_shorter(name):
    track = load_track(name)
    line, centre = racing_line(track), line_through(track, track.centre)
    widths = np.array([track.widths_at(s) for s in line.station_s])
    over = np.maximum(line.offset - widths[:, 1], -widths[:, 0] - line.offset) + EDGE_MARGIN_M
    # In a hairpin whose radius is close to the track's half width, "metres left of the centreline" is
    # ambiguous, so a few points there may read as slightly outside.
    assert np.mean(over > 0.15) < 0.002
    assert over.max() < EDGE_MARGIN_M + 0.1
    bending = lambda l: np.mean(l.curvature**2) * l.length
    assert bending(line) < 0.75 * bending(centre)
    assert 1 / np.abs(line.curvature).max() > 8  # no car could follow a tighter kink
    assert 0.97 * track.length < line.length < track.length
    assert line.station_s[0] < 10 or line.station_s[0] > track.length - 10
