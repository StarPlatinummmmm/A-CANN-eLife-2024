"""Compare grid-geodesic and paper connectivity on a matched T-maze traversal."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize

from alternation import (ACTIVITY_CORNER_COLS, CUE_Y_RAD, INPUT_CORNER_COLS, N,
                         PROBE_RATE_TO_HZ, maze_mask, simulate, summarize)

CONDITIONS = ("euclidean", "geodesic")
BACKENDS = ("numpy", "canns")  # The paper sheet and the place-cell network.
TITLES = ("Periodic Euclidean · paper model", "Grid geodesic · CANNs place cells")
BLUE, RED = "#2468a0", "#ba493f"


def run(out, seed):
    for backend, metric in zip(BACKENDS, CONDITIONS):
        times, frames = [], []
        def capture(i, time, field):
            if i % 50 == 0:
                times.append(time)
                frames.append(field.T[::-1, ::-1].astype(np.float32))
        trace = simulate(seed, backend, observe=capture, metric=metric)
        _, indices = summarize(trace)
        np.savez_compressed(out/f"{metric}.npz", trace=trace, indices=indices,
                            times=times, frames=frames, seed=seed)


def draw(out, data, seed):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "axes.linewidth": .65, "legend.fontsize": 8, "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False})
    mask = maze_mask(INPUT_CORNER_COLS) & maze_mask(ACTIVITY_CORNER_COLS)
    axis = np.arange(N)*(2*np.pi/N)-np.pi
    # Screen-right is negative lateral position; upward follows the stem.
    x_plot, y_plot = -axis[::-1], axis
    maze = mask.T[:, ::-1]
    lateral_lim = max(np.abs(d["trace"][:, 3]).max() for d in data)*1.10
    rate_lim = max(d["trace"][:, 4:].max() for d in data)*1.07
    fig, axes = plt.subplots(3, 2, figsize=(210/25.4, 156/25.4), sharex="row",
                             sharey="row", gridspec_kw={"height_ratios":[1.35,1,1]})
    fig.subplots_adjust(left=.11, right=.98, top=.93, bottom=.08, wspace=.14, hspace=.40)
    reports = {}
    for j, (metric, title, d) in enumerate(zip(CONDITIONS, TITLES, data)):
        t, cue, center_x, center_y, left, right = d["trace"].T
        report, peaks = summarize(d["trace"])
        report.update(seed=seed, cells=int(mask.sum()), event_count=len(peaks),
                      last_event_open_at_end=bool(abs(center_y[-1]) >= report["branch_entry_threshold_rad"]),
                      median_abs_lateral_peak_rad=float(np.median(abs(center_y[peaks]))) if peaks else None)
        reports[metric] = report
        space, lateral, probes = axes[:, j]
        space.set_title(title, weight="bold", pad=4)
        space.contourf(x_plot, y_plot, maze.astype(float), levels=[.5,1.5], colors=["#eff2f4"])
        space.contour(x_plot, y_plot, maze.astype(float), levels=[.5], colors=["#9baab3"],linewidths=.7)
        space.plot(-center_y, center_x, color=BLUE, lw=.8, label="Decoded position")
        space.plot(np.full(len(cue), -CUE_Y_RAD), cue, color="#363c42", lw=1.1, ls="--", label="Position cue")
        space.set(xlim=(-2.55,2.55),ylim=(-1.69,2.65),aspect="equal")
        space.axis("off")
        space.text(-2.35,2.55,"Left"); space.text(2.35,2.55,"Right",ha="right")
        if j == 0:
            space.legend(loc="lower left", frameon=False, handlelength=1.4)
        lateral.plot(t,center_y,c=BLUE,lw=.9)
        lateral.scatter(t[peaks],center_y[peaks],s=6,c="#172f46",zorder=3)
        for threshold in [-.3,.3]:
            lateral.axhline(threshold,c="#8799a5",lw=.55,ls="--")
        lateral.set(ylim=(-lateral_lim,lateral_lim),xlim=(-.51,t[-1]+.02))
        probes.plot(t,left,color=BLUE,lw=1,label="Left probe")
        probes.plot(t,right,color=RED,lw=1,label="Right probe")
        probes.set(xlabel="Time on Fig. 5 axis (s)",xlim=(-.51,t[-1]+.02),ylim=(0,rate_lim))
        if j == 0:
            lateral.set_ylabel("Decoded lateral\nposition (rad)")
            probes.set_ylabel("Probe firing rate (Hz)")
            probes.legend(loc="upper left",frameon=False)
    for i, ax in enumerate(axes.flat):
        slot=ax.get_subplotspec().get_position(fig)
        fig.text(slot.x0-.043,slot.y1+.012,"abcdef"[i],weight="bold",fontsize=10)
    for ext in ("png","pdf"):
        fig.savefig(out/f"comparison.{ext}",dpi=200)
    plt.close(fig)
    (out/"metrics.json").write_text(json.dumps(reports,indent=2)+"\n")

    # Same frames, physical extent and absolute firing-rate scale for both clips.
    np.testing.assert_array_equal(data[0]["times"],data[1]["times"])
    times = data[0]["times"]
    which = np.flatnonzero((times>=1.2)&(times<=2.0))
    fields = [d["frames"][which]*PROBE_RATE_TO_HZ for d in data]
    cmap = plt.colormaps["jet"].copy()
    cmap.set_bad("white")
    norm = Normalize(0,max(float(f.max()) for f in fields))
    fig, axs = plt.subplots(1,2,figsize=(7,3.5))
    fig.subplots_adjust(left=.04,right=.89,top=.85,bottom=.08,wspace=.04)
    oriented = maze[::-1]
    rr,cc = np.nonzero(oriented)
    images, markers = [], []
    for j, ax in enumerate(axs):
        images.append(ax.imshow(np.ma.array(fields[j][0],mask=~oriented),cmap=cmap,norm=norm,interpolation="nearest"))
        markers.append(ax.plot([],[],marker="+",mec="white",mew=1.2,ms=7)[0])
        ax.set_title(TITLES[j],weight="bold")
        ax.set(xlim=(cc.min()-4,cc.max()+4),ylim=(rr.max()+4,rr.min()-4))
        ax.axis("off")
    bar = fig.colorbar(images[0],cax=fig.add_axes([.91,.24,.016,.49]))
    bar.set_label("Firing rate (Hz)")
    clock = fig.suptitle("",fontsize=8)
    def update(k):
        t=times[which[k]]
        cue=np.interp(t,data[0]["trace"][:,0],data[0]["trace"][:,1])
        for j in range(2):
            images[j].set_data(np.ma.array(fields[j][k],mask=~oriented))
            markers[j].set_data([N-1-(CUE_Y_RAD+np.pi)*N/(2*np.pi)],
                                [N-1-(cue+np.pi)*N/(2*np.pi)])
        clock.set_text(f"{t:.3f} s   ·   + position cue")
    FuncAnimation(fig,update,frames=len(which)).save(out/"junction.gif",writer=PillowWriter(fps=10),dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=87055)
    parser.add_argument("--plot-only",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.plot_only:
        run(args.out,args.seed)
    with np.load(args.out/"euclidean.npz") as eu, np.load(args.out/"geodesic.npz") as geo:
        if int(eu["seed"]) != args.seed or int(geo["seed"]) != args.seed:
            raise ValueError("The saved simulations must both match --seed")
        np.testing.assert_array_equal(eu["trace"][:,:2],geo["trace"][:,:2])
        draw(args.out,[eu,geo],args.seed)
