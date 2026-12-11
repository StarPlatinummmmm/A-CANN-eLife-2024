"""Render the model's measured position input in native CANNs spatial coordinates."""
from pathlib import Path
import sys

from canns_lib.spatial import Agent, Environment
import numpy as np

FIGURE_WIDTH = 210 / 25.4
FIGURE_STYLE = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8}
CUE = "#ad482b"


def recorded_agent(env, time_ms, positions):
    """Replay the exported samples. Agent history starts at the first update."""
    intervals = np.diff(time_ms) / 1000
    agent = Agent(env, init_pos=positions[0], rng_seed=0)
    for dt, position in zip(np.r_[intervals[0], intervals], positions, strict=True):
        agent.update(dt=dt, forced_next_position=position)
    return agent


def plot_ring_cue(ax, time_ms, cue, *, size=3):
    """Use the native 1D time-position plot on the paper's ms and radian axes."""
    env = Environment(dimensionality="1D", boundary_conditions="periodic", scale=2*np.pi)
    agent = recorded_agent(env, time_ms, (np.asarray(cue) + np.pi)[:, None])
    agent.plot_trajectory(ax=ax, framerate=None, color=CUE, alpha=1)
    dots = ax.collections[-1]
    offsets = dots.get_offsets().copy()
    # Native 1D plots use minutes and the periodic interval [0, 2π).
    offsets[:, 0] = (offsets[:, 0] - offsets[0, 0]) * 60_000 + time_ms[0]
    offsets[:, 1] -= np.pi
    dots.set_offsets(offsets)
    dots.set_sizes([size])
    dots.set_label("Position input")
    ax.set(xlabel="Time (ms)", ylabel="Position (rad)", xlim=(time_ms[0], time_ms[-1]),
           ylim=(-np.pi, np.pi))
    return dots


def maze_geometry():
    """Native solid boundary at the pixel edges of the oriented Fig. 5 field."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tmaze"))
    from alternation import ACTIVITY_CORNER_COLS, CUE_Y_RAD, N, maze_environment

    # The activity polygon is the narrower shoulder of the two Fig. 5 masks.
    # Rotate its native radian coordinates onto the atlas's pixel-edge axes.
    state = maze_environment(ACTIVITY_CORNER_COLS).render_state()
    xmin, _, _, ymax = state["extent"]
    forward, lateral = np.asarray(state["boundary"]).T
    spacing = 2*np.pi/N
    boundary = np.column_stack((ymax-lateral, forward-xmin)) / spacing
    env = Environment(boundary=boundary.round().tolist(), dx=1.)
    return env, (ymax-CUE_Y_RAD)/spacing
