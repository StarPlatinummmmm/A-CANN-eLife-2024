"""Shared post-Euler sampling and data products for the linear-track experiments."""
from pathlib import Path
import csv
import sys
import numpy as np
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'reproductions/tracking'))
from linear_experiments import GRID, PROBE, DT, FIELD, Trace, trajectory, gated_ring
from figure4_backend import WIDTH, TAU, TAU_V, CELLS, GAIN_HZ
from elife_linear import INPUT_AMPLITUDE

def table(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

def wrap(x):
    return np.angle(np.exp(1j*x))

def new_ring(m):
    import brainpy.math as bm
    import jax.numpy as jnp
    bm.enable_x64()
    kernel = np.roll(np.exp(-GRID**2/(2*WIDTH**2))/(np.sqrt(2*np.pi)*WIDTH), CELLS//2)
    net = gated_ring(kernel, m)
    grid = jnp.asarray(GRID)
    basis = jnp.exp(1j*grid)
    def step(cue, off):
        net.active.value = 1.-off
        d = jnp.abs(grid-cue)
        drive = INPUT_AMPLITUDE*jnp.exp(-jnp.minimum(d, 2*jnp.pi-d)**2/(4*WIDTH**2))
        _, raw, _ = net.step(drive)
        rates = net.active.value*raw
        summary = jnp.stack([jnp.angle(basis@rates), rates.max(), rates[PROBE], net.v.value[PROBE]])
        return summary, rates
    return net, step

def advance(step, cues, off=None, *, output='compact'):
    import brainpy.math as bm
    if off is None:
        off = np.zeros(len(cues))
    if output == 'warm':
        def sample(c,g):
            step(c,g)
        bm.for_loop(sample, (cues,off))
        return
    if output == 'rates':
        summary, rates = bm.for_loop(step,(cues,off))
        return np.asarray(summary), np.asarray(rates)*GAIN_HZ
    return np.asarray(bm.for_loop(lambda c,g: step(c,g)[0], (cues,off)))

def trace(cues, summary, off=None):
    center, height, probe, adaptation = summary.T
    silent = np.zeros(len(cues),bool) if off is None else off.astype(bool)
    return Trace((np.arange(len(cues))+1)*DT, cues, np.where(height>0,wrap(center-cues),np.nan),
                 height, probe, adaptation, silent)

def clock(t):
    """Deep population-height minima, independent of cue and probe; exclude gaps."""
    valid = np.isfinite(t.displacement) & ~t.silent
    edges = np.diff(np.r_[False,valid,False].astype(int))
    for start,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        height = t.height[start:end]*GAIN_HZ
        minima = find_peaks(-height,prominence=0.1)[0]
        if len(minima)<2:
            continue
        # Split the two alternating depth levels using their largest gap.
        depths = np.sort(height[minima])
        gap = np.argmax(np.diff(depths))
        cutoff = (depths[gap]+depths[gap+1])/2
        deep = minima[height[minima]<=cutoff]+start
        for a,b in zip(deep,deep[1:]):
            yield int(a),int(b)

def save_trace(path,t):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **t._asdict(), center_rad=wrap(t.cue+t.displacement),
                        drive_probe=INPUT_AMPLITUDE*np.exp(-wrap(t.cue-GRID[PROBE])**2/(4*WIDTH**2)))

def cell_events(t, cycles, rates, cell, threshold, field_limit=FIELD):
    offset = wrap(t.cue-GRID[cell])
    peaks = find_peaks(rates,height=threshold*rates.max())[0]
    peaks = peaks[(abs(offset[peaks])<=field_limit)&~t.silent[peaks]]
    output = []
    for a,b in cycles:
        for p in peaks[(peaks>=a)&(peaks<b)]:
            # Actual decoded motion around a peak; wrap safely across the ring seam.
            slope = wrap(t.cue[p+1]+t.displacement[p+1]-t.cue[p-1]-t.displacement[p-1])
            branch = 'forward' if slope>=0 else 'reverse'
            center = offset[p] + wrap(t.cue[a:b]+t.displacement[a:b]-t.cue[p])
            stage = 'entry' if center.max()<0 else ('exit' if center.min()>0 else 'middle')
            output.append(dict(cell=cell, threshold=threshold, time_ms=t.ms[p], position=offset[p],
                               phase=2*np.pi*(p-a)/(b-a),peak_hz=rates[p],branch=branch,
                               stage=stage,cycle_start_ms=t.ms[a],cycle_end_ms=t.ms[b]))
    return output
