"""Build the linear-track comparison from the Fig. 4a,d,e network and Wang Fig. 1B."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.signal import find_peaks

from elife_linear import integrate


def phase_profiles(backend):
    frames = []
    _, (animal, center, _) = integrate(150, 1, backend=backend, sample_activity=lambda _, r: frames.append(r.copy()))
    rates = np.array(frames) * 5000  # Source Fig. 4ade.m conversion to Hz.
    relative = np.unwrap(center) - np.unwrap(animal)
    relative -= round(np.median(relative) / (2*np.pi)) * 2*np.pi
    rate_peak = rates.max(axis=1)
    minima = find_peaks(-rate_peak, prominence=.6)[0]
    # Two rate minima occur per oscillation. Deep-to-deep defines a full cycle.
    if len(minima) < 2:
        raise ValueError("No complete rate-defined cycle for the phase profile.")
    cutoff = (rate_peak[minima].min() + rate_peak[minima].max()) / 2
    troughs = minima[rate_peak[minima] < cutoff]
    if len(troughs) < 2:
        raise ValueError("The trace contains fewer than two deep rate minima.")
    angles = np.arange(360)
    positions = np.linspace(-.72, 1.3, 170)
    cells = np.linspace(-np.pi, np.pi, rates.shape[1], endpoint=False)
    cycles, peaks, centers = [], [], []
    # Rotate all three rows together to put the first deep trough at 80°.
    for start, end in zip(troughs[:-1], troughs[1:]):
        index = start + (end-start) * ((angles-80) % 360) / 360
        lower = index.astype(int)
        weight = index-lower
        profiles = []
        for i, w in zip(lower, weight):
            a = np.interp(positions+animal[i], cells, rates[i], period=2*np.pi)
            b = np.interp(positions+animal[i+1], cells, rates[i+1], period=2*np.pi)
            profiles.append(a*(1-w)+b*w)
        cycles.append(profiles)
        peaks.append((1-weight)*rate_peak[lower]+weight*rate_peak[lower+1])
        centers.append((1-weight)*relative[lower]+weight*relative[lower+1])
    ridge = np.mean(centers, axis=0)
    peak = np.mean(peaks, axis=0)
    boundaries = find_peaks(-np.tile(peak, 3), prominence=.6)[0]
    per_cycle = boundaries[(boundaries >= 360) & (boundaries < 720)] - 360
    if len(per_cycle) != 2:
        raise ValueError(f"The two-window overlay needs two measured minima; found {len(per_cycle)}.")
    first, switch = per_cycle
    print(f"{len(cycles)} cycles; rate minima {first}°, {switch}°; "
          f"peak rate {peak.min():.2f}–{peak.max():.2f} Hz", flush=True)
    return positions, np.mean(cycles, axis=0).T, peak, ridge, (first, switch)


def draw(source, output, backend="canns"):
    y, activity, peak, ridge, boundaries = phase_profiles(backend)
    if source is not None:
        original = Image.open(source).convert("RGB")
        assert original.size == (940, 505)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":15, "axes.linewidth":1.2,
                         "axes.labelcolor":"#223734", "text.color":"#223734",
                         "xtick.color":"#223734", "ytick.color":"#223734"})
    fig = plt.figure(figsize=(16,8), facecolor="white")
    degrees = np.arange(721)
    for side, origin in enumerate((.055,.55) if source is not None else (.055,)):
        fig.text(origin,.938,("Simulation","Experiments")[side],fontsize=25,weight="bold",
                 color=("#09695e","#a24730")[side])
        fig.text(origin,.895,("A-CANN · eLife Fig. 4 model","Wang et al. · Science 2020 · Fig. 1B")[side],fontsize=15)
        fig.add_artist(plt.Line2D([origin,origin+.412],[.873,.873],color="#9caba7",lw=1,transform=fig.transFigure))
        fig.text(origin+.209,.821,"Linear track",fontsize=17,weight="bold",ha="center")
        left = origin+.042
        width = .335
        heat = fig.add_axes([left,.465,width,.322])
        strength = fig.add_axes([left,.287,width,.142])
        clock = fig.add_axes([left,.173,width,.077])
        bar = fig.add_axes([left+width+.009,.465,.009,.322])
        if side == 0:
            plotted=heat.pcolormesh(degrees,y,activity[:,degrees%360],shading="auto",cmap="hot",vmin=0,vmax=15)
            fig.colorbar(plotted,cax=bar,ticks=[0,5,10,15])
            bar.set_ylabel("Firing rate (Hz)")
            heat.set(ylim=(y[0],y[-1]),yticks=[-.5,0,.5,1],ylabel="Relative position (rad)")
            first, switch = boundaries
            last = first + 360
            for a,b in [(first,switch),(switch,last)]:
                segment = np.arange(a, b + 1)
                local_ridge = ridge[segment % 360]
                low, high = sorted((local_ridge.argmin(), local_ridge.argmax()))
                indices = segment[low+6:high-5]
                heat.plot(indices,ridge[indices%360],ls="--",color="#76cfff",lw=3.1)
            strength.plot(degrees,peak[degrees%360],color="#252525",lw=3.1)
            strength.set(ylabel="Peak rate (Hz)",ylim=(5,15),yticks=[5,10,15])
            clock.plot(degrees,-np.cos(np.deg2rad(degrees)),color="#333333",lw=2.4)
            clock.set(yticks=[],ylim=(-1.15,1.15))
            clock.set_ylabel("Phase\nguide", rotation=0, ha="right", va="center", labelpad=5)
            for ax in (strength,clock):
                ax.axvspan(first,switch,color="#f9e7c0",zorder=0)
                ax.axvspan(switch,last,color="#d8deed",zorder=0)
            for ax in (heat,strength,clock):
                for boundary in (first,switch,last,switch+360):
                    ax.axvline(boundary,color="white" if ax==heat else "#737373",lw=1.35,ls=":")
        else:
            # Only the interiors of the published linear-track plots, with the
            # original fitted slopes, confidence marks and shaded phase windows.
            def original_row(ax, bounds, limits):
                ax.imshow(original.crop(bounds),extent=(0,720,*limits),aspect="auto",interpolation="nearest")
            original_row(heat,(559,53,898,248),(-60,60))
            heat.set(ylabel="Relative position (cm)",yticks=[-60,0,60])
            original_row(strength,(559,265,898,346),(2.2,3.8))
            strength.set(ylabel="Max. prob. (×10⁻²)",yticks=[2.2,3,3.8])
            original_row(clock,(559,364,898,397),(-1,1))
            clock.set(ylabel="Theta",yticks=[])
            bar.imshow(original.crop((915,120,926,215)),extent=(0,1,0,.040),aspect="auto")
            bar.set(xticks=[],yticks=[0,.020,.040],yticklabels=["0",".020",".040"],ylabel="Probability")
            bar.yaxis.tick_right()
            bar.yaxis.set_label_position("right")
            first,switch,last=(80,250,435)
        for ax in (heat,strength,clock):
            ax.set(xlim=(0,720),xticks=[0,180,360,540,720])
            if ax!=clock:
                ax.tick_params(axis="x",bottom=False,labelbottom=False)
        clock.set_xlabel("Theta phase (°)")
        for a,b,name,color in ((first,switch,"Reverse","#fbebcf"),(switch,last,"Forward","#dde2ee")):
            fig.text(left+width*(a+b)/1440,.058,name,ha="center",va="center",fontsize=14,
                     bbox=dict(facecolor=color,edgecolor="none",boxstyle="round,pad=.23"))
    crop = "tight" if source is None else None
    fig.savefig(output,bbox_inches=crop,dpi=215)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment",type=Path,nargs="?")
    parser.add_argument("out",type=Path)
    parser.add_argument("--backend", choices=("canns", "numpy"), default="canns")
    args=parser.parse_args()
    draw(args.experiment,args.out,args.backend)
