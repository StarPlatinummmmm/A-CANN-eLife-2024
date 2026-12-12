"""Compact CANNs recordings for Figs. 3, 4 and 6. All internal times are in ms."""
from functools import lru_cache
from itertools import islice
from typing import NamedTuple

import numpy as np
from scipy.signal import find_peaks

from elife_linear import INITIAL_CUE_RAD, INPUT_AMPLITUDE
from figure4_backend import CELLS, WIDTH, DT, TAU, TAU_V, INHIBITION, GAIN_HZ
from linear_task import tracking_positions

# MATLAB N/2 is Python index 255. Python's zero-position neuron is index 256.
PROBE = CELLS // 2 - 1
GRID = np.linspace(-np.pi,np.pi,CELLS,endpoint=False)
LAPS = 4
FIELD = 2.5 * WIDTH  # Fig. 4gh analysis radius
# Same displacement prominence as the Fig. 3 population reference.
PROMINENCE_RAD = .1


class Trace(NamedTuple):
    ms: np.ndarray
    cue: np.ndarray
    displacement: np.ndarray
    height: np.ndarray
    probe: np.ndarray
    adaptation: np.ndarray
    silent: np.ndarray


@lru_cache(maxsize=2)
def trajectory(speed):
    if speed <= 0:
        raise ValueError('Expected positive speed in model coordinates per ms')
    duration = LAPS*2*np.pi/speed
    n = int(np.ceil(duration/DT))
    cues = np.fromiter(islice(tracking_positions(INITIAL_CUE_RAD,speed,DT,'canns'),n),float,count=n)
    return cues,int(np.floor(duration*(LAPS-1)/LAPS/DT))+1


def gated_ring(kernel, m):
    import brainpy.math as bm
    from elife_canns import TrackingRing

    class SilencingRing(TrackingRing):
        def _accel_Irec(self, rate):
            # Fig. 6 sets r(x,t)=0. The cue, U and V continue to evolve.
            return self.active.value * super()._accel_Irec(rate)

    net = SilencingRing(kernel,INHIBITION,m,TAU,TAU_V,DT,width=WIDTH)
    net.active = bm.Variable(bm.asarray(1.0))
    return net


def record(m,speed,*,silence_ms=0, onset_ms=None, keep_rates=False):
    """Use the update order and final lap of fig4c.m, retaining only requested samples."""
    import brainpy.math as bm
    import jax.numpy as jnp
    bm.enable_x64()
    cues, begin = trajectory(speed)
    t=(np.arange(len(cues))-begin+1)*DT
    if onset_ms is None:
        onset_ms=t[begin+np.argmin(abs(cues[begin:]-GRID[PROBE]))]-silence_ms/2
    silent=(t>=onset_ms)&(t<onset_ms+silence_ms)
    if silence_ms<0 or (silence_ms>0 and (onset_ms<t[begin] or onset_ms+silence_ms>t[-1])):
        raise ValueError('Silence must fit in the retained lap')
    kernel=np.roll(np.exp(-GRID**2/(2*WIDTH**2))/(np.sqrt(2*np.pi)*WIDTH),CELLS//2)
    net=gated_ring(kernel,m)
    x = jnp.asarray(GRID)
    basis=jnp.exp(1j*x)
    def step(cue, off):
        net.active.value=1.-off
        d=jnp.abs(x-cue)
        drive=INPUT_AMPLITUDE*jnp.exp(-jnp.minimum(d,2*jnp.pi-d)**2/(4*WIDTH**2))
        _,rate,_=net.step(drive)
        rate=rate*net.active.value
        error=jnp.angle((basis@rate)*jnp.exp(-1j*cue))
        values=(error,rate.max(),rate[PROBE],net.v.value[PROBE])
        return (*values,rate) if keep_rates else values
    recorded=bm.for_loop(step,(cues,silent.astype(float)))
    delta,height,probe,adaptation=(np.asarray(a[begin:]) for a in recorded[:4])
    if not all(np.isfinite(a).all() for a in (delta,height,probe,adaptation)):
        raise ArithmeticError("Nonfinite network output")
    delta=np.where(height>0,delta,np.nan)
    trace=Trace(t[begin:],cues[begin:],delta,height,probe,adaptation,silent[begin:])
    if keep_rates:
        return trace,np.asarray(recorded[4][begin:])*GAIN_HZ
    return trace


def means_by_direction(delta, height):
    """Ar_ratio.m assigns each earlier sample by the subsequent offset increment."""
    direction=np.diff(delta)
    def avg(mask):
        return float(np.mean(height[:-1][mask])) if mask.any() else None
    forward, reverse=avg(direction>=0),avg(direction<0)
    return dict(forward=forward, reverse=reverse,
                reverse_ratio=reverse/forward if forward and reverse is not None else None,
                reverse_samples=int(sum(direction<0)))


def events(trace, threshold=.1):
    """Only interpolate phase inside uninterrupted pairs of population troughs."""
    active=np.isfinite(trace.displacement)&~trace.silent
    runs=np.diff(np.r_[False,active,False].astype(int))
    offsets=np.angle(np.exp(1j*(trace.cue-GRID[PROBE])))
    rows=[]
    for a,b in zip(np.flatnonzero(runs==1),np.flatnonzero(runs==-1)):
        d=trace.displacement[a:b]
        troughs=find_peaks(-d,prominence=PROMINENCE_RAD)[0]+a
        peaks=find_peaks(trace.probe[a:b],height=threshold*trace.probe.max())[0]+a
        for lo,hi in zip(troughs,troughs[1:]):
            turn=lo+np.argmax(trace.displacement[lo:hi+1])
            for p in peaks[(peaks>=lo)&(peaks<hi)]:
                if abs(offsets[p])>FIELD:
                    continue
                rows.append(dict(time_ms=float(trace.ms[p]), position=float(offsets[p]),
                    branch='forward' if p<turn else 'reverse', phase=float(2*np.pi*(p-lo)/(hi-lo)),
                    peak_hz=float(trace.probe[p]*GAIN_HZ),cycle_start_ms=float(trace.ms[lo])))
    return rows
