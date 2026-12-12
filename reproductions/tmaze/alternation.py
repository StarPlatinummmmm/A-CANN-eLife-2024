"""Reproduce alternating branch sweeps from the published eLife Fig. 5b–d model."""
import argparse
import csv
import json
import sys
from dataclasses import dataclass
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
SPACING = 2 * np.pi / N  # Lattice pitch in radians.
# The released cue is exp(-d²/8a²), twice the width of the recurrent kernel.
INPUT_BUMP_WIDTH = 2 * WIDTH
# The place-cell network does not normalise its input bump, so its amplitude is
# the total drive the released protocol prescribes on this lattice.
PLACE_CELL_INPUT_AMPLITUDE = ((INPUT_NORM_AMP / CELL_AREA_RATIO) * SPACING**2
                              / (2 * np.pi * INPUT_BUMP_WIDTH**2))
CHUNK_STEPS = 2000  # Place-cell activity reaches the observers in blocks.


def maze_task(diagonal):
    """Open-loop navigation task whose environment is the Fig. 5 track."""
    from maze_task import t_maze_task
    band = int(WIDTH * BAND_FACTOR / np.pi * N)
    return t_maze_task(N, band, JUNCTION_WIDTH, diagonal, dt=DT * TAU_SEC)


def maze_mask(diagonal, backend="numpy"):
    if backend == "canns":
        from maze_task import lattice_mask
        coord = np.linspace(-np.pi, np.pi, N, endpoint=False)
        return lattice_mask(maze_task(diagonal), coord)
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


def _readouts(i, rate_grid, basis, cue):
    """Population-vector centres and the two Fig. 5 probe rates for one step."""
    ycenter = np.angle(rate_grid.sum(axis=1) @ basis)
    xcenter = np.angle(rate_grid.sum(axis=0) @ basis)
    probe_l = rate_grid[N//2+50-1, 3*N//4-1]
    probe_r = rate_grid[N//2-50-1, 3*N//4-1]
    time = (i*DT - WARMUP_MODEL_TIME)*TAU_SEC + PLOT_TIME_OFFSET_S
    return (time, cue, xcenter, ycenter, probe_l*PROBE_RATE_TO_HZ, probe_r*PROBE_RATE_TO_HZ)


@dataclass
class PlaceCellRun:
    """The task, network and trajectory behind a place-cell simulation."""

    task: object
    model: object
    trajectory: np.ndarray
    cells: tuple  # Lattice (row, col) of the network's place cells.
    steps: np.ndarray | None = None  # Simulation indices of the collected frames.
    activity: np.ndarray | None = None  # Collected place-cell activity (frames, cells).
    adaptation: np.ndarray | None = None  # Collected adaptation (frames, cells).


def place_cell_run(seed, *, observe=None, observe_state=None, noise_sd=INPUT_NOISE_SD,
                   adaptation_strength=ADAPTATION_STRENGTH, cue_y=CUE_Y_RAD, steps=None,
                   collect_stride=None):
    """Run the Fig. 5 protocol on the place-cell network and return samples and context.

    ``collect_stride`` retains the place-cell activity and adaptation of every
    n-th step, which is what the CANNs theta-sweep animation consumes.
    """
    import brainpy.math as bm
    from elife_canns import GaussianPlaceCellNetwork
    from maze_task import stem_trajectory

    nsteps = steps or int(np.ceil((np.pi/2-WIDTH/2)/(STEM_SPEED*DT)))
    track = maze_task(ACTIVITY_CORNER_COLS)
    trajectory = stem_trajectory(track, nsteps, DT, STEM_SPEED, TAU_SEC)
    # The sensory offset belongs to the cue, not to the animal's path.
    cue = np.array(trajectory, dtype=float)
    cue[:, 1] += cue_y
    track.set_grid_resolution(SPACING, SPACING)
    geodesic = track.compute_geodesic_distance_matrix()
    # The navigation grid is a bounding-box window of the paper lattice with y
    # descending, so its cells map back onto the lattice by index arithmetic.
    coord = np.linspace(-np.pi, np.pi, N, endpoint=False)
    grid = geodesic.cost_grid
    col0 = int(round((grid.x_centers[0] - coord[0]) / SPACING))
    row0 = int(round((grid.y_centers[0] - coord[0]) / SPACING))
    rows, cols = geodesic.accessible_indices.T
    row, col = row0 - rows, col0 + cols
    active = np.zeros((N, N), dtype=bool)
    active[row, col] = True
    np.testing.assert_array_equal(active, maze_mask(ACTIVITY_CORNER_COLS, "numpy"))

    model = GaussianPlaceCellNetwork(
        geodesic, tau=1., tau_v=TAU_V, noise_strength=noise_sd, k=5*CELL_AREA_RATIO,
        m=adaptation_strength, a=WIDTH, A=PLACE_CELL_INPUT_AMPLITUDE, J0=CELL_AREA_RATIO, g=1.)
    bm.set_dt(DT)
    bm.random.seed(seed)
    basis = np.exp(1j * coord)

    def step(i, pos):
        model(pos, 1.)
        return model.r.value, model.v.value

    samples, collected, collected_v, indices = [], [], [], []
    for start in range(0, nsteps, CHUNK_STEPS):
        stop = min(start + CHUNK_STEPS, nsteps)
        rates, adaptation = bm.for_loop(step, (bm.arange(start, stop), cue[start:stop]))
        for offset in range(stop - start):
            i = start + offset
            if collect_stride and i % collect_stride == 0:
                collected.append(np.asarray(rates[offset], dtype=np.float32))
                collected_v.append(np.asarray(adaptation[offset], dtype=np.float32))
                indices.append(i)
            if i*DT <= WARMUP_MODEL_TIME:
                continue
            rate_grid = np.zeros((N, N))
            rate_grid[row, col] = np.asarray(rates[offset])
            v = np.asarray(adaptation[offset])
            time = (i*DT - WARMUP_MODEL_TIME)*TAU_SEC + PLOT_TIME_OFFSET_S
            if observe is not None:
                observe(i, time, rate_grid)
            if observe_state is not None:
                observe_state(i, time, rate_grid, v, row, col)
            samples.append(_readouts(i, rate_grid, basis, trajectory[i, 0]))
    run = PlaceCellRun(track, model, trajectory, (row, col),
                       np.asarray(indices) if collect_stride else None,
                       np.asarray(collected) if collect_stride else None,
                       np.asarray(collected_v) if collect_stride else None)
    return np.asarray(samples), run


def _numpy_simulation(seed, nsteps, observe, observe_state, cue_y, noise_sd, adaptation_strength):
    """Fig. 5 as released: periodic Euclidean kernel on the masked sheet."""
    coord = np.linspace(-np.pi, np.pi, N, endpoint=False)
    displacement = np.stack(np.meshgrid(coord + np.pi, coord + np.pi), axis=-1)
    displacement = (displacement + np.pi) % (2*np.pi) - np.pi
    kernel = CELL_AREA_RATIO / (2*np.pi*WIDTH**2) * np.exp(-np.sum(displacement**2, axis=-1)/(2*WIDTH**2))
    kernel_fft = rfft2(kernel)
    input_mask = maze_mask(INPUT_CORNER_COLS, "numpy")
    active = maze_mask(ACTIVITY_CORNER_COLS, "numpy")
    rows, cols = np.nonzero(input_mask)
    keep = active[rows, cols]
    row, col = rows[keep], cols[keep]
    rate_grid = np.zeros((N, N))
    u = np.zeros(len(col))
    v = np.zeros_like(u)
    basis = np.exp(1j * coord)
    k = 5 * CELL_AREA_RATIO
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(nsteps):
        loc, lateral = (i+1)*DT*STEM_SPEED, 0.
        dx = (coord-loc+np.pi) % (2*np.pi) - np.pi
        # The sensory offset belongs to the cue, even if it falls outside the track.
        dy = (coord-(lateral+cue_y)+np.pi) % (2*np.pi) - np.pi
        gy = np.exp(-dy**2/(8*WIDTH**2))[rows]
        signal = np.exp(-dx**2/(8*WIDTH**2))[cols]*gy + noise_sd*rng.standard_normal(len(cols))
        signal *= (INPUT_NORM_AMP / CELL_AREA_RATIO)/np.maximum(signal, 0).sum()
        recurrence = irfft2(kernel_fft*rfft2(rate_grid), s=rate_grid.shape)
        u = np.maximum(u + DT*(-u+recurrence[row, col]-v+signal[keep]), 0)
        v += DT/TAU_V*(-v+adaptation_strength*u)
        squared = u**2
        rates = squared/(1+k*squared.sum())
        rate_grid[row, col] = rates
        if i*DT > WARMUP_MODEL_TIME:
            time = (i*DT - WARMUP_MODEL_TIME)*TAU_SEC + PLOT_TIME_OFFSET_S
            if observe is not None:
                observe(i, time, rate_grid)
            if observe_state is not None:
                observe_state(i, time, rate_grid, v, row, col)
            samples.append(_readouts(i, rate_grid, basis, loc))
    return np.asarray(samples)


def simulate(seed, backend="canns", observe=None, *, observe_state=None, metric=None,
             cue_y=CUE_Y_RAD, noise_sd=INPUT_NOISE_SD, adaptation_strength=ADAPTATION_STRENGTH,
             steps=None):
    """Run the prescribed central-arm traversal and return the retained readouts.

    The CANNs backend drives a geodesic place-cell network from the navigation
    task; the NumPy backend keeps the released periodic Euclidean sheet.
    """
    if backend == "canns":
        if metric not in (None, "geodesic"):
            raise ValueError("The CANNs backend uses geodesic place-cell connectivity")
        samples, _ = place_cell_run(seed, observe=observe, observe_state=observe_state,
                                    noise_sd=noise_sd, adaptation_strength=adaptation_strength,
                                    cue_y=cue_y, steps=steps)
        return samples
    if backend == "numpy":
        if metric not in (None, "euclidean"):
            raise ValueError("The NumPy backend reproduces the periodic Euclidean model")
        nsteps = steps or int(np.ceil((np.pi/2-WIDTH/2)/(STEM_SPEED*DT)))
        return _numpy_simulation(seed, nsteps, observe, observe_state, cue_y, noise_sd, adaptation_strength)
    raise ValueError(f"Unknown backend: {backend}")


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
    parser.add_argument('--metric', choices=['euclidean', 'geodesic'], default=None)
    args = parser.parse_args()
    # Each backend fixes its connectivity; record the one that actually ran.
    metric = args.metric or ('geodesic' if args.backend == 'canns' else 'euclidean')
    samples = simulate(args.seed,args.backend,metric=args.metric)
    report, indices = summarize(samples)
    report.update(seed=args.seed,backend=args.backend,metric=metric)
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
