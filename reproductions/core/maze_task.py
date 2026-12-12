"""Spatial environment and prescribed central-arm traversal for eLife Fig. 5."""
import numpy as np
from canns.task.open_loop_navigation import (ActionPolicy, CustomOpenLoopNavigationTask,
                                             OpenLoopNavigationTask)


def t_maze_boundary(n, band, shoulder, diagonal):
    """Make a solid polygon along the outer pixel edges, in model radians."""
    spacing = 2*np.pi/n
    junction = 3*n//4 - band
    stop = 3*n//4 + band + 2*shoulder  # exclusive, one-based column
    lower, upper = [], []
    for column in range(n//4 + 1, stop):
        offset = column - junction
        # Half-widths are exclusive distances from the one-based centre row.
        half_width = n if offset > shoulder else band + shoulder
        if offset <= 0:
            half_width = band
        elif offset <= diagonal:
            half_width = min(half_width, band + offset)
        first = max(n//8 + 1, n//2 - half_width + 1)
        last = min(7*n//8 - 1, n//2 + half_width - 1)
        # A one-based centre k is at (k-1)*spacing - pi.
        left = (column - 1.5)*spacing - np.pi
        for side, edge in ((lower, first - 1.5), (upper, last - .5)):
            height = edge*spacing - np.pi
            if not side or side[-1][1] != height:
                if side:
                    side.append((left, side[-1][1]))
                side.append((left, height))
    right = (stop - 1.5)*spacing - np.pi
    for side in (lower, upper):
        side.append((right, side[-1][1]))
    return lower + upper[::-1]


def t_maze_task(n, band, shoulder, diagonal, *, dt, duration=0., speed=0., start_pos=(0., 0.)):
    """Open-loop navigation task whose environment is the Fig. 5 track.

    The default duration builds the environment only; callers that need a
    trajectory replay it through ``stem_trajectory``.
    """
    return OpenLoopNavigationTask(
        boundary=t_maze_boundary(n, band, shoulder, diagonal), dx=2*np.pi/n, start_pos=start_pos,
        duration=duration, dt=dt, speed_mean=speed, speed_std=0., rotational_velocity_std=0.,
        rng_seed=0, progress_bar=False)


def lattice_mask(task, coord):
    """Query membership in row (y), column (x) order on the periodic sheet."""
    inside = task.env.check_if_position_is_in_environment
    return np.fromiter((inside((x, y)) for y in coord for x in coord),
                       dtype=bool, count=coord.size**2).reshape(coord.size, coord.size)


class StemTraversalPolicy(ActionPolicy):
    """Prescribed central-arm traversal: the cue advances along x on the midline."""

    def __init__(self, dt, speed):
        self.dt, self.speed = dt, speed

    def compute_action(self, step_idx, agent):
        return {"forced_next_position": np.array([(step_idx + 1) * self.dt * self.speed, 0.])}


def stem_trajectory(task, steps, dt, speed, seconds_per_unit):
    """Replay the prescribed stem traversal and return the animal's (x, y) per step."""
    step_seconds = dt * seconds_per_unit
    replay = CustomOpenLoopNavigationTask(
        boundary=task.boundary, dx=task.dx, start_pos=task.start_pos,
        duration=steps * step_seconds, dt=step_seconds, speed_mean=speed / seconds_per_unit,
        speed_std=0., rotational_velocity_std=0., rng_seed=0, progress_bar=False,
        action_policy=StemTraversalPolicy(dt, speed))
    # The base class truncates the step count from the duration; the protocol fixes it.
    replay.total_steps = int(steps)
    replay.run_steps = np.arange(replay.total_steps)
    replay.get_data()
    return replay.data.position
