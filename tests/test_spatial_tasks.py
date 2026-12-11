"""Numerical contracts for the cue trajectories and the two Fig. 5 mask edges."""
from itertools import islice
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproductions/core"))
sys.path.insert(0, str(ROOT / "reproductions/tmaze"))

from alternation import (ACTIVITY_CORNER_COLS, DT, INPUT_CORNER_COLS, STEM_SPEED,
                         TAU_SEC, maze_environment, maze_mask)
from linear_task import figure4_positions, tracking_positions
from maze_task import stem_trajectory


class SpatialTasks(unittest.TestCase):
    def test_tracking_first_update_and_periodic_wrap(self):
        initial, speed, dt = np.pi - .001, .001, .3
        def samples(backend):
            return list(islice(tracking_positions(initial, speed, dt, backend), 10))
        np.testing.assert_allclose(samples("canns"), samples("numpy"), atol=1e-14, rtol=0)

    def test_figure4_first_sample_and_repeated_laps(self):
        # The source computes the displacement from the integer time index.
        # Small cumulative errors can change downstream spike samples.
        speed, dt = .4 / 144 * .5, .3
        count = int((8 * np.pi / speed) / dt)
        reference = (speed * np.arange(count) * dt) % (2 * np.pi) - np.pi
        native = np.fromiter(islice(figure4_positions(speed, dt), count), dtype=float)
        np.testing.assert_array_equal(native, reference)

    def test_tmaze_polygon_cells_and_prescribed_motion(self):
        for corner in (INPUT_CORNER_COLS, ACTIVITY_CORNER_COLS):
            np.testing.assert_array_equal(maze_mask(corner, "canns"), maze_mask(corner, "numpy"))
        track = maze_environment(ACTIVITY_CORNER_COLS)
        count = 11459  # Number of prescribed steps in the Fig. 5 traversal.
        path = np.array(list(stem_trajectory(track, count, DT, STEM_SPEED, TAU_SEC)))
        expected = np.arange(1, count + 1) * DT * STEM_SPEED
        np.testing.assert_array_equal(path[:, 0], expected)
        np.testing.assert_array_equal(path[:, 1], np.zeros(count))


if __name__ == "__main__":
    unittest.main()
