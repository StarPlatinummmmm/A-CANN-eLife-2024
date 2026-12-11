"""Constant-speed cues on the periodic eLife track (radians, model time in ms)."""
from itertools import count
from math import pi


def _ring_agent(initial, speed, dt):
    from canns_lib.spatial import Agent, Environment

    # The spatial API uses seconds and the interval [0, 2π).
    velocity = speed * 1000
    environment = Environment(dimensionality="1D", scale=2 * pi, boundary_conditions="periodic")
    return Agent(environment, init_pos=[initial + pi], init_vel=[velocity], rng_seed=0,
                 params={"dt": dt / 1000, "speed_mean": velocity, "speed_std": 0.,
                         "save_history": False})


def tracking_positions(initial, speed, dt, backend):
    """Tracking protocols advance the cue once before driving the network."""
    if backend == "canns":
        agent = _ring_agent(initial, speed, dt)
        while True:
            agent.update()
            yield agent.pos[0] - pi
    elif backend == "numpy":
        loc = initial
        while True:
            loc += speed * dt
            if loc >= pi:
                loc -= 2 * pi
            yield loc
    else:
        raise ValueError(f"Unknown backend: {backend}")


def figure4_positions(speed, dt):
    """Figure 4g–h samples at t=0 and prescribes displacement by integer step."""
    agent = _ring_agent(-pi, speed, dt)
    yield agent.pos[0] - pi
    for step in count(1):
        # The agent wraps the prescribed displacement. Retain the released
        # multiplication order because spike positions are exported at full precision.
        agent.update(forced_next_position=[speed * step * dt])
        yield agent.pos[0] - pi
