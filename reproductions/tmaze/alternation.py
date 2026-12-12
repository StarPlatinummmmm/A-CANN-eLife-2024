"""Reproduce alternating branch sweeps from the published eLife Fig. 5b–d model."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

HERE = Path(__file__).resolve().parent
N = 256
DT = 0.1
WIDTH = 0.3
# Fig. 5 parameters were calibrated on a 128 x 128 grid. The area ratio keeps
# spatial integrals comparable when a sum spans more lattice sites.
REF_GRID = 128
CELL_AREA_RATIO = (REF_GRID / N) ** 2
INPUT_NORM_AMP = 190  # Positive input summed over the reference grid.
TAU_V = 50  # Adaptation time constant in units of the membrane time constant.
# Source Code 1 Fig. 5: mbar=190, tau_v/tau=50, hence m=3.80.
# Appendix 1—table 3 instead gives tau_v/tau=144/3 and m=3.96.
ADAPTATION_STRENGTH = 190 / TAU_V
INPUT_NOISE_SD = .01  # Fig. 5 source: additive Gaussian cue noise before normalization.
STEM_SPEED = 0.0062 / 5  # Central-arm cue advancement in radians per model time unit.
CUE_Y_RAD = -0.02  # Fig. 5 source: fixed lateral displacement places the cue just off the midline.
WARMUP_MODEL_TIME = 300  # Discard the initial transient before sampling.
TAU_SEC = 0.003  # One model time unit corresponds to the 3 ms membrane time constant.
PLOT_TIME_OFFSET_S = -0.5  # Fig. 5 source: align the retained segment to the published Fig. 5 time axis.
PROBE_RATE_TO_HZ = 2e4  # Fig. 5 source display conversion from dimensionless probe rate to Hz.
BAND_FACTOR = 0.7  # Released mask scales the central-arm half-width with the kernel width.
JUNCTION_WIDTH = 10 * N // 256  # Junction shoulder in columns (10 on the published grid).
INPUT_CORNER_COLS = 5  # Input support tapers over the first five junction columns.
ACTIVITY_CORNER_COLS = JUNCTION_WIDTH  # Activity tapers across the full shoulder.


def maze_environment(diagonal):
    from maze_task import t_maze_environment
    band = int(WIDTH * BAND_FACTOR / np.pi * N)
    return t_maze_environment(N, band, JUNCTION_WIDTH, diagonal)


def maze_mask(diagonal, backend="numpy"):
    if backend == "canns":
        from maze_task import lattice_mask
        coord = np.linspace(-np.pi, np.pi, N, endpoint=False)
        return lattice_mask(maze_environment(diagonal), coord)
    if backend != "numpy":
        raise ValueError(f"Unknown backend: {backend}")
    # Use the author's one-based inclusive row and column indices.
    y, x = np.ogrid[1:N+1, 1:N+1]
    b = int(WIDTH * BAND_FACTOR / np.pi * N)
    w = JUNCTION_WIDTH
    edge = 3*N//4 - b
    active = (x > N//4) & (y > N//8) & (y < 7*N//8) & (x < 3*N//4+b+2*w)
    active &= (x > edge) | (abs(y - N//2) < b)
    active &= (x > edge+w) | (abs(y - N//2) < b+w)
    active &= (x <= edge) | (x > edge+diagonal) | (abs(y - N//2) < b + x-edge)
    return active


def simulate(seed, backend="canns", observe=None, *, observe_state=None, metric="euclidean",
             cue_y=CUE_Y_RAD, noise_sd=INPUT_NOISE_SD, adaptation_strength=ADAPTATION_STRENGTH):
    coord = np.linspace(-np.pi, np.pi, N, endpoint=False)
    displacement = np.stack(np.meshgrid(coord + np.pi, coord + np.pi), axis=-1)
    displacement = (displacement + np.pi) % (2*np.pi) - np.pi
    kernel = CELL_AREA_RATIO / (2*np.pi*WIDTH**2) * np.exp(-np.sum(displacement**2, axis=-1)/(2*WIDTH**2))
    nsteps = int(np.ceil((np.pi/2-WIDTH/2)/(STEM_SPEED*DT)))
    input_mask = maze_mask(INPUT_CORNER_COLS, backend)
    if backend == "canns":
        from maze_task import lattice_mask, stem_trajectory
        track = maze_environment(ACTIVITY_CORNER_COLS)
        active = lattice_mask(track, coord)
        trajectory = stem_trajectory(track, nsteps, DT, STEM_SPEED, TAU_SEC)
    else:
        active = maze_mask(ACTIVITY_CORNER_COLS, backend)
        trajectory = ((step*DT*STEM_SPEED, 0.) for step in range(1, nsteps + 1))
    rows, cols = np.nonzero(input_mask)
    keep = active[rows,cols]
    row, col = rows[keep], cols[keep]
    rate_grid = np.zeros((N, N))
    u = np.zeros(len(col))
    v = np.zeros_like(u)
    basis = np.exp(1j * coord)
    k = 5 * CELL_AREA_RATIO
    if metric == "geodesic":
        if backend != "canns":
            raise ValueError("The geodesic comparison uses the CANNs backend")
        from geodesic import gaussian_weights
        from elife_canns import GeodesicMazeSheet
        weights = gaussian_weights(input_mask & active, 2*np.pi/N, WIDTH, kernel[0, 0])
        model = GeodesicMazeSheet(weights, kernel, row, col, width=WIDTH, k=k, m=adaptation_strength, tau_v=TAU_V, dt=DT)
    elif metric != "euclidean":
        raise ValueError(f"Unknown distance metric: {metric}")
    elif backend == "canns":
        from elife_canns import MazeSheet
        model = MazeSheet(kernel, row, col, width=WIDTH, k=k, m=adaptation_strength, tau_v=TAU_V, dt=DT)
    elif backend == "numpy":
        kernel_fft = rfft2(kernel)
    else:
        raise ValueError(f"Unknown backend: {backend}")
    rng = np.random.default_rng(seed)
    samples = []
    for i, (loc, lateral) in enumerate(trajectory):
        dx = (coord-loc+np.pi)%(2*np.pi)-np.pi
        # The sensory offset belongs to the cue, even if it falls outside the track.
        dy = (coord-(lateral+cue_y)+np.pi)%(2*np.pi)-np.pi
        gy = np.exp(-dy**2/(8*WIDTH**2))[rows]
        signal = np.exp(-dx**2/(8*WIDTH**2))[cols]*gy + noise_sd*rng.standard_normal(len(cols))
        signal *= (INPUT_NORM_AMP / CELL_AREA_RATIO)/np.maximum(signal, 0).sum()
        if backend == "canns":
            rates, adaptation = model.advance(signal[keep])
            v = np.asarray(adaptation)
        else:
            recurrence = irfft2(kernel_fft*rfft2(rate_grid), s=rate_grid.shape)
            u = np.maximum(u + DT*(-u+recurrence[row,col]-v+signal[keep]), 0)
            v += DT/TAU_V*(-v+adaptation_strength*u)
            squared = u**2
            rates = squared/(1+k*squared.sum())
        rate_grid[row,col] = rates
        if i*DT > WARMUP_MODEL_TIME:
            time = (i*DT - WARMUP_MODEL_TIME)*TAU_SEC + PLOT_TIME_OFFSET_S
            if observe is not None:
                observe(i, time, rate_grid)
            if observe_state is not None:
                observe_state(i, time, rate_grid, v, row, col)
            # Population-vector approximation to expectation2 (absent from supplement).
            ycenter = np.angle(rate_grid.sum(axis=1)@basis)
            xcenter = np.angle(rate_grid.sum(axis=0)@basis)
            probe_l = rate_grid[N//2+50-1,3*N//4-1]
            probe_r = rate_grid[N//2-50-1,3*N//4-1]
            samples.append((time,loc,xcenter,ycenter,probe_l*PROBE_RATE_TO_HZ,probe_r*PROBE_RATE_TO_HZ))
    return np.asarray(samples)


def summarize(samples, threshold_rad=WIDTH):
    """One kernel width separates arm visits from midline fluctuations."""
    t, _, _, y, left, right = samples.T
    events = []
    for sign, name in ((1,'L'),(-1,'R')):
        threshold = sign*y >= threshold_rad
        transitions = np.diff(np.r_[False,threshold,False].astype(int))
        for begin,end in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)):
            peak = begin + np.argmax(sign*y[begin:end])
            events.append((int(peak),name))
    events.sort()
    sides = ''.join(side for _,side in events)
    peak_indices = [p for p,_ in events]
    probeseq = []
    for name, signal in [('L',left),('R',right)]:
        peaks, _ = find_peaks(signal, prominence=.05*signal.max(), distance=round(.05/(DT*TAU_SEC)))
        probeseq.extend((int(p),name) for p in peaks)
    return {'seed':None,'grid':[N,N],'time_step_model_units':DT,'analysis_window_s':[float(t[0]),float(t[-1])],
            'branch_entry_threshold_rad':threshold_rad,'branch_sequence':sides,'transitions':max(0,len(sides)-1),
            'opposite_transitions':sum(a!=b for a,b in zip(sides,sides[1:])),
            'median_event_interval_s':float(np.median(np.diff(t[peak_indices]))) if len(events)>1 else None,
            'probe_peak_sequence_5pct_prominence':''.join(name for _,name in sorted(probeseq))}, peak_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=87055)
    parser.add_argument('--backend',choices=['canns','numpy'],default='canns')
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--metric', choices=['euclidean', 'geodesic'], default='euclidean')
    args = parser.parse_args()
    samples = simulate(args.seed,args.backend,metric=args.metric)
    report, indices = summarize(samples)
    report.update(seed=args.seed,backend=args.backend,metric=args.metric)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    with (args.out/'branches.csv').open('w',newline='') as stream:
        writer=csv.writer(stream); writer.writerow(['time_s','arm','center_y_rad'])
        for i in indices:
            writer.writerow([samples[i,0], 'L' if samples[i,3]>0 else 'R', samples[i,3]])
    t,_,_,y,left,right=samples.T
    fig,ax=plt.subplots(2,1,sharex=True,figsize=(8,4.4),layout='constrained')
    ax[0].plot(t,y,color='#273e5e',lw=1.4)
    ax[0].scatter(t[indices],y[indices],s=14,color='#bd6730')
    ax[0].set_ylabel('Decoded lateral\nposition (rad)')
    ax[1].plot(t,left,label='Left arm',lw=1.5,color='#a95732')
    ax[1].plot(t,right,label='Right arm',lw=1.5,color='#247d85')
    ax[1].set(xlabel='Time on author plot axis (s)',ylabel='Probe rate (Hz)')
    ax[1].legend(frameon=False)
    for a in ax: a.spines[['top','right']].set_visible(False)
    fig.savefig(args.out/'alternation.png',dpi=160)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
