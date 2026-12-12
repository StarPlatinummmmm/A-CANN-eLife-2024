"""Constant-speed cues on the periodic eLife track (radians, model time in ms)."""
import numpy as np
from canns.task.tracking import CustomTracking1D


class TrajectoryOnlyModel:
    """Stand-in model for callers that only need a task's cue positions."""

    shape = (1,)

    def get_stimulus_by_pos(self, pos):
        raise NotImplementedError("Pass a CANN model to generate the stimulus sequence")


class _RingTask(CustomTracking1D):
    """Shared plumbing for the two released cue protocols."""

    def __init__(self, cann_instance, initial, speed, dt, steps):
        self.initial, self.speed, self.dt_ms = float(initial), float(speed), float(dt)
        self.steps = int(steps)
        super().__init__(config={"cann_instance": cann_instance, "Iext": [self.initial],
                                 "duration": [self.steps * self.dt_ms], "time_step": self.dt_ms})
        # The base class rounds the step count from the duration; the protocols fix it.
        self.total_steps = self.steps
        self.run_steps = np.arange(self.steps) * self.dt_ms

    @property
    def positions(self):
        """Cue positions in radians, one per step."""
        return self._make_Iext_sequence()[:, 0]


class RingTracking1D(_RingTask):
    """Constant-speed cue on the periodic ring, wrapped into [-pi, pi).

    The cue advances once before its first sample, as in the released protocols.
    Pass a CANN model to turn the positions into a stimulus sequence with
    ``get_data()``; ``TrajectoryOnlyModel`` is enough for positions alone.
    """

    def _make_Iext_sequence(self):
        loc = self.initial
        positions = np.empty(self.steps)
        for step in range(self.steps):
            loc += self.speed * self.dt_ms
            if loc >= np.pi:
                loc -= 2 * np.pi
            positions[step] = loc
        return positions.reshape(-1, 1)


class PrescribedLapTracking1D(_RingTask):
    """Fig. 4g–h samples at t=0 and prescribes displacement by integer step."""

    def __init__(self, cann_instance, speed, dt, steps):
        super().__init__(cann_instance, -np.pi, speed, dt, steps)

    def _make_Iext_sequence(self):
        # Retain the released multiplication order because spike positions are
        # exported at full precision.
        steps = np.arange(self.steps)
        return ((self.speed * steps * self.dt_ms) % (2 * np.pi) - np.pi).reshape(-1, 1)
