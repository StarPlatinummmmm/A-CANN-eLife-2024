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


def maze_mask(diagonal):
    # Use the author's one-based inclusive row and column indices.
    y, x = np.ogrid[1:N+1, 1:N+1]
    b = int(WIDTH * 0.7 / np.pi * N)
    w = 10 * N // 256
    edge = 3*N//4 - b
    active = (x > N//4) & (y > N//8) & (y < 7*N//8) & (x < 3*N//4+b+2*w)
    active &= (x > edge) | (abs(y - N//2) < b)
    active &= (x > edge+w) | (abs(y - N//2) < b+w)
    active &= (x <= edge) | (x > edge+diagonal) | (abs(y - N//2) < b + x-edge)
    return active


def simulate(seed, backend="canns", observe=None, *, observe_state=None):
    coord = np.linspace(-np.pi, np.pi, N, endpoint=False)
    displacement = np.stack(np.meshgrid(coord + np.pi, coord + np.pi), axis=-1)
    displacement = (displacement + np.pi) % (2*np.pi) - np.pi
    kernel = (128/N)**2 / (2*np.pi*WIDTH**2) * np.exp(-np.sum(displacement**2, axis=-1)/(2*WIDTH**2))
    input_mask, active = maze_mask(5), maze_mask(10)
    rows, cols = np.nonzero(input_mask)
    keep = active[rows,cols]
    row, col = rows[keep], cols[keep]
    rate_grid = np.zeros((N, N))
    u = np.zeros(len(col))
    v = np.zeros_like(u)
    basis = np.exp(1j * coord)
    velocity, speed_y = 0.0062/5, -0.02
    dy = (coord[rows]-speed_y+np.pi)%(2*np.pi)-np.pi
    gy = np.exp(-dy**2/(8*WIDTH**2))
    k, m = 5*(128/N)**2, 190/50
    if backend == "canns":
        from elife_canns import MazeSheet
        model = MazeSheet(kernel, row, col, k=k, m=m, tau_v=50., dt=DT)
    elif backend == "numpy":
        kernel_fft = rfft2(kernel)
    else:
        raise ValueError(f"Unknown backend: {backend}")
    rng = np.random.default_rng(seed)
    nsteps = int(np.ceil((np.pi/2-WIDTH/2)/(velocity*DT)))
    samples = []
    for i in range(nsteps):
        loc = (i+1)*DT*velocity
        dx = (coord-loc+np.pi)%(2*np.pi)-np.pi
        signal = np.exp(-dx**2/(8*WIDTH**2))[cols]*gy + 0.01*rng.standard_normal(len(cols))
        signal *= (190*(N/128)**2)/np.maximum(signal, 0).sum()
        if backend == "canns":
            rates, adaptation = model.advance(signal[keep])
            v = np.asarray(adaptation)
        else:
            recurrence = irfft2(kernel_fft*rfft2(rate_grid), s=rate_grid.shape)
            u = np.maximum(u + DT*(-u+recurrence[row,col]-v+signal[keep]), 0)
            v += DT/50*(-v+m*u)
            squared = u**2
            rates = squared/(1+k*squared.sum())
        rate_grid[row,col] = rates
        if i*DT > 300:
            time = (i*DT-300)*.003-.5
            if observe is not None:
                observe(i, time, rate_grid)
            if observe_state is not None:
                observe_state(i, time, rate_grid, v, row, col)
            # Population-vector approximation to expectation2 (absent from supplement).
            ycenter = np.angle(rate_grid.sum(axis=1)@basis)
            xcenter = np.angle(rate_grid.sum(axis=0)@basis)
            probe_l = rate_grid[N//2+50-1,3*N//4-1]
            probe_r = rate_grid[N//2-50-1,3*N//4-1]
            samples.append((time,loc,xcenter,ycenter,probe_l*2e4,probe_r*2e4))
    return np.asarray(samples)


def summarize(samples):
    t, _, _, y, left, right = samples.T
    events = []
    for sign, name in ((1,'L'),(-1,'R')):
        threshold = sign*y >= .3
        transitions = np.diff(np.r_[False,threshold,False].astype(int))
        for begin,end in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)):
            peak = begin + np.argmax(sign*y[begin:end])
            events.append((int(peak),name))
    events.sort()
    sides = ''.join(side for _,side in events)
    peak_indices = [p for p,_ in events]
    probeseq = []
    for name, signal in [('L',left),('R',right)]:
        peaks, _ = find_peaks(signal, prominence=.05*signal.max(), distance=round(.05/(DT*.003)))
        probeseq.extend((int(p),name) for p in peaks)
    return {'seed':None,'grid':[N,N],'time_step_model_units':DT,'analysis_window_s':[float(t[0]),float(t[-1])],
            'branch_entry_threshold_rad':.3,'branch_sequence':sides,'transitions':max(0,len(sides)-1),
            'opposite_transitions':sum(a!=b for a,b in zip(sides,sides[1:])),
            'median_event_interval_s':float(np.median(np.diff(t[peak_indices]))) if len(events)>1 else None,
            'probe_peak_sequence_5pct_prominence':''.join(name for _,name in sorted(probeseq))}, peak_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=87055)
    parser.add_argument('--backend',choices=['canns','numpy'],default='canns')
    parser.add_argument('--out',type=Path,default=HERE)
    args = parser.parse_args()
    samples = simulate(args.seed,args.backend)
    report, indices = summarize(samples)
    report.update(seed=args.seed,backend=args.backend)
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
