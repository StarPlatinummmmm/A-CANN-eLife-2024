"""Paper-specific conventions on the official CANNs models (float64)."""
import brainpy.math as bm
import jax
import jax.numpy as jnp
import numpy as np
from canns.models.basic.cann import CANN1D_SFA
from canns.models.basic.theta_sweep_model import PlaceCellNetwork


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


class GaussianPlaceCellNetwork(PlaceCellNetwork):
    """Fig. 5 connectivity on canns' geodesic place-cell network.

    ``PlaceCellNetwork`` exponentiates the geodesic length itself
    (``exp(-d / 2a²)``); the released model uses a Gaussian in distance,
    ``exp(-d² / 2a²)``, for the recurrent kernel. Its cue is wider still,
    ``exp(-d² / 8a²)``, so the input bump keeps ``a`` as the recurrent width
    and doubles it for the drive.
    """

    def __init__(self, *args, **kwargs):
        bm.enable_x64()
        super().__init__(*args, **kwargs)

    def make_connection(self):
        @jax.vmap
        def kernel_row(d):
            # d: (cell_num,) geodesic distances from one cell to all others
            return self.J0 * bm.exp(-0.5 * bm.square(d / self.a)) / (2 * bm.pi * self.a**2)

        return kernel_row(self.D)

    def input_bump(self, animal_pos):
        cell_idx = self.get_geodesic_index_by_pos(animal_pos)
        # An invalid position yields -1; clip it and zero the bump instead.
        d = self.D[bm.maximum(cell_idx, 0)]
        bump = self.A * bm.exp(-0.5 * bm.square(d / (2 * self.a)))
        return bm.where(cell_idx >= 0, bump, bm.zeros_like(bump))
