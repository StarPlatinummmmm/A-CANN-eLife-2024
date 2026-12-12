"""Paper-specific Euler conventions on the official CANNs SFA models (float64)."""
import brainpy.math as bm
import jax.numpy as jnp
import numpy as np
from canns.models.basic.cann import CANN1D_SFA, CANN2D_SFA


class TrackingRing(CANN1D_SFA):
    """Retain the released periodic grid, rate gain and Fig. 2g adaptation order."""

    def __init__(self, kernel, k, m, tau, tau_v, dt, gain=1., *, width, simultaneous=False):
        bm.enable_x64()
        bm.set_dt(dt)
        self.gain = gain
        self.simultaneous = simultaneous
        self.step_dt = dt
        # The official update consumes normalized rates before applying the gain.
        self.spectrum = jnp.fft.rfft(jnp.asarray(kernel) * gain)
        super().__init__(num=len(kernel), k=k, m=m, tau=tau, tau_v=tau_v, a=width)
        self.advance = bm.jit(self.step)

    def make_conn(self):
        self.x = bm.linspace(self.z_min, self.z_max, self.shape[0], endpoint=False)
        return super().make_conn()

    def _accel_Irec(self, rate):
        return jnp.fft.irfft(self.spectrum * jnp.fft.rfft(rate), n=self.shape[0])

    def step(self, drive):
        # Fig. 2g uses a simultaneous Euler step for the slow current.
        old_u, old_v = self.u.value, self.v.value
        super().update(drive)
        if self.simultaneous:
            self.v.value = old_v + self.step_dt / self.tau_v * (self.m * old_u - old_v)
        self.u.value = jnp.maximum(self.u.value, 0.)
        squared = self.u.value ** 2
        rate = self.gain * squared / (1 + self.k * jnp.sum(squared))
        return self.u.value, rate, self.r.value


class Figure4Ring:
    """Interface used by the archived Fig. 4 analysis, which samples the pre-step rate."""

    def __init__(self, n, k, m, kernel, tau, tau_v, periodic, *, width):
        if not periodic or n != len(kernel):
            raise ValueError("Expected a periodic Fig. 4 ring")
        self.model = TrackingRing(kernel, k, m, tau, tau_v, tau / 10, width=width)

    def update(self, drive, dt):
        if dt != self.model.step_dt:
            raise ValueError("Fig. 4 time step differs from the model configuration")
        _, _, rate_before_step = self.model.advance(drive)
        self.r = np.asarray(rate_before_step)


class MazeSheet(CANN2D_SFA):
    """Use the released maze mask and an exact convolution on its embedding grid."""

    def __init__(self, kernel, row, col, *, k, m, tau_v, dt, width):
        bm.enable_x64()
        bm.set_dt(dt)
        self.kernel = jnp.asarray(kernel)
        self.spectrum = jnp.fft.rfft2(self.kernel)
        self.row, self.col = jnp.asarray(row), jnp.asarray(col)
        self.step_dt = dt
        super().__init__(length=kernel.shape[0], k=k, m=m, tau=1., tau_v=tau_v, a=width)
        self.advance = bm.jit(self.step)

    def make_conn(self):
        # Store one translated kernel rather than a 65536-by-65536 dense matrix.
        self.x = bm.linspace(self.z_min, self.z_max, self.length, endpoint=False)
        return self.kernel

    def _accel_Irec(self, flat_rate):
        field = flat_rate.reshape(self.kernel.shape)
        return jnp.fft.irfft2(self.spectrum * jnp.fft.rfft2(field), s=field.shape).ravel()

    def step(self, drive):
        zeros = jnp.zeros_like(self.u.value)
        old_v = self.v.value[self.row, self.col]
        super().update(zeros.at[self.row, self.col].set(drive))
        u = jnp.maximum(self.u.value[self.row, self.col], 0.)
        self.u.value = zeros.at[self.row, self.col].set(u)
        # Fig. 5 rectifies U before updating V, and both fields vanish off the maze.
        v = old_v + self.step_dt / self.tau_v * (-old_v + self.m * u)
        self.v.value = zeros.at[self.row, self.col].set(v)
        squared = u ** 2
        return squared / (1 + self.k * jnp.sum(squared)), v


class GeodesicMazeSheet(MazeSheet):
    """Replace only the recurrent operator of the Fig. 5 CANN."""

    def __init__(self, weights, kernel, row, col, **parameters):
        bm.enable_x64()
        self.weights = bm.Variable(jnp.asarray(weights))
        super().__init__(kernel, row, col, **parameters)

    def _accel_Irec(self, flat_rate):
        field = flat_rate.reshape(self.kernel.shape)
        recurrence = self.weights.value @ field[self.row, self.col]
        return jnp.zeros_like(field).at[self.row, self.col].set(recurrence).ravel()
