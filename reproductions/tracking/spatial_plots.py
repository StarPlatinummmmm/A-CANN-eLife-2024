"""Render the model's measured position input in native CANNs spatial coordinates."""
from pathlib import Path
import sys

import numpy as np
from canns.task.open_loop_navigation import CustomOpenLoopNavigationTask, OpenLoopNavigationTask

FIGURE_WIDTH = 210 / 25.4
FIGURE_STYLE = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8}
CUE = "#ad482b"


class RecordedTraversalTask(CustomOpenLoopNavigationTask):
    """Replay exported samples in an environment, one forced position per interval."""

    def __init__(self, task, time_ms, positions):
        self.recorded = np.asarray(positions, dtype=float)
        intervals = np.diff(time_ms) / 1000
        # Agent history starts at the first update, so every sample is replayed.
        self.intervals = np.r_[intervals[0], intervals]
        super().__init__(boundary=task.boundary, dx=task.dx, start_pos=self.recorded[0],
                         duration=float(self.intervals.sum()), dt=float(self.intervals[0]),
                         speed_mean=0., speed_std=0., rotational_velocity_std=0., rng_seed=0,
                         progress_bar=False)
        self.total_steps = len(self.recorded)
        self.run_steps = np.arange(self.total_steps)

    def _update_step(self, step_idx):
        self.dt = float(self.intervals[step_idx])
        return {"forced_next_position": self.recorded[step_idx]}


def recorded_task(task, time_ms, positions):
    """Replay the exported samples in ``task``'s environment and return the replay."""
    replay = RecordedTraversalTask(task, time_ms, positions)
    replay.get_data()
    return replay


def plot_ring_cue(ax, time_ms, cue, *, size=3):
    """Plot sampled cue positions directly on the model's millisecond/radian axes."""
    dots = ax.scatter(time_ms, cue, s=size, color=CUE, label="Position input")
    ax.set(xlabel="Time (ms)", ylabel="Position (rad)", xlim=(time_ms[0], time_ms[-1]),
           ylim=(-np.pi, np.pi))
    return dots


def maze_geometry():
    """Navigation task on the pixel-edge axes of the oriented Fig. 5 field."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tmaze"))
    from alternation import ACTIVITY_CORNER_COLS, CUE_Y_RAD, N, maze_task

    # The activity polygon is the narrower shoulder of the two Fig. 5 masks.
    # Rotate its native radian coordinates onto the atlas's pixel-edge axes.
    state = maze_task(ACTIVITY_CORNER_COLS).env.render_state()
    xmin, _, _, ymax = state["extent"]
    forward, lateral = np.asarray(state["boundary"]).T
    spacing = 2*np.pi/N
    boundary = np.column_stack((ymax-lateral, forward-xmin)) / spacing
    task = OpenLoopNavigationTask(boundary=boundary.round().tolist(), dx=1., start_pos=(0., 0.),
                                  duration=0., dt=1e-3, speed_mean=0., speed_std=0.,
                                  rotational_velocity_std=0., rng_seed=0, progress_bar=False)
    return task, (ymax-CUE_Y_RAD)/spacing
