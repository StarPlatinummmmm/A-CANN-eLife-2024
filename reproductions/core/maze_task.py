"""Spatial environment and prescribed central-arm traversal for eLife Fig. 5."""
import numpy as np
from canns_lib.spatial import Agent, Environment


def t_maze_environment(n, band, shoulder, diagonal):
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
    return Environment(boundary=lower + upper[::-1], dx=spacing)


def lattice_mask(environment, coord):
    """Query membership in row (y), column (x) order on the periodic sheet."""
    inside = environment.check_if_position_is_in_environment
    return np.fromiter((inside((x, y)) for y in coord for x in coord),
                       dtype=bool, count=coord.size**2).reshape(coord.size, coord.size)


def stem_trajectory(environment, steps, dt, speed, seconds_per_unit):
    """Replay the prescribed stem traversal and yield the animal's (x, y)."""
    step_seconds = dt * seconds_per_unit
    agent = Agent(environment, params={"dt": step_seconds, "save_history": False},
                  init_pos=(0., 0.), init_vel=(speed / seconds_per_unit, 0.), rng_seed=0)
    for step in range(1, steps + 1):
        agent.update(dt=step_seconds, forced_next_position=(step*dt*speed, 0.))
        yield agent.pos
