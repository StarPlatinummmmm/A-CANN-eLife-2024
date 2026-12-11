"""Make four explanatory movies from model activity. The journal movies are separate references."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproductions/tracking"))
from elife_linear import integrate
from spatial_plots import CUE, FIGURE_STYLE, FIGURE_WIDTH, plot_ring_cue

@plt.rc_context(FIGURE_STYLE)
def regime_movie(atlas, out):
    payload = (atlas / "elife-fig2g-frames.js").read_text().split("=", 1)[1].strip().rstrip(";")
    d = json.loads(payload)
    u = np.array(d["u"]) * d["uMax"] / 255
    x = np.linspace(*d["x"], u.shape[-1])
    time_ms = np.arange(len(d["input"])) * d["stepMs"]
    fig, (axes, paths) = plt.subplots(2, 3, figsize=(FIGURE_WIDTH, 92/25.4),
                                     layout="constrained", sharey="row")
    artists = []
    for j, (ax, name) in enumerate(zip(axes, ["Traveling wave", "Oscillatory tracking", "Smooth tracking"])):
        net, = ax.plot(x, u[j, 0], color="#2266cc", lw=2.8, label="Network drive")
        cue, = ax.plot([], [], "--", color=CUE, lw=2, label="Position input")
        ax.set(title=f"{name}   α = {d['alpha'][j]}", xlabel="Ring position (rad)", xlim=(-np.pi,np.pi),
               ylim=(0, max(d["uMax"], max(d["alpha"]))*1.1))
        path = paths[j]
        cue_path = plot_ring_cue(path, time_ms, d["input"])
        # A peak can cross the periodic seam. Samples show its location without
        # drawing a spurious line across the full width of the track.
        peak = path.scatter(time_ms, x[d["peakIndex"][j]], s=3, color="#2266cc", label="Network peak")
        cursor = path.axvline(0, color="#46535b", lw=.8)
        if j:
            path.set_ylabel("")
        artists.append((net,cue,cursor))
    axes[0].set_ylabel("Amplitude")
    fig.legend([net, cue, peak, cue_path], ["Network drive", "Input drive", "Network peak", "Position input"],
               loc="outside lower center", ncols=4, frameon=False)
    writer = FFMpegWriter(fps=30, codec="libx264", extra_args=["-pix_fmt","yuv420p"])
    with writer.saving(fig, str(out), 127):
        for i, loc in enumerate(d["input"]):
            dist = (x-loc+np.pi)%(2*np.pi)-np.pi
            for j,(net,cue,cursor) in enumerate(artists):
                cursor.set_xdata([time_ms[i], time_ms[i]])
                net.set_ydata(u[j,i])
                cue.set_data(x, d["alpha"][j]*np.exp(-dist**2/(4*d["width"]**2)))
            writer.grab_frame()
    plt.close(fig)

@plt.rc_context(FIGURE_STYLE)
def cell_movie(mbar, out):
    # Same update, gain and input speed as fig4ade.m and fig4bdf.m.
    snapshots = []
    def observe(step, rates):
        if step % 30 == 0:
            snapshots.append(5000*rates[::4].copy())
    t, (cue, center, _) = integrate(mbar, 1, sample_activity=observe)
    rate = np.array(snapshots)
    t,cue,center = t[::30],cue[::30],center[::30]
    crossing = np.flatnonzero((cue[:-1]<0) & (cue[1:]>=0)).item()
    t -= np.interp(0, cue[crossing:crossing+2], t[crossing:crossing+2])
    keep = abs(t)<=1000
    t,rate,cue,center = t[keep],rate[keep],cue[keep],center[keep]
    probe = rate[:,64]
    x = np.linspace(-np.pi,np.pi,128,endpoint=False)
    fig,(pop,path,cell)=plt.subplots(1,3,figsize=(FIGURE_WIDTH,60/25.4),layout="constrained")
    cue_path = plot_ring_cue(path, t, cue)
    decoded, = path.plot(t,center,color="#2266cc",lw=1,label="Decoded position")
    path.set(title="Population tracking", xlabel="Time from input crossing (ms)", xlim=(-1000,1000))
    cursor = path.axvline(t[0],color="#46535b",lw=.8)
    line, = pop.plot(x,rate[0],color="#2266cc",lw=2.7)
    pos=pop.axvline(cue[0],color=CUE,ls="--",label="Position input")
    pop.set(title="Population",xlabel="Preferred position (rad)",ylabel="Firing rate (Hz)",ylim=(0,rate.max()*1.08))
    fig.legend([pos, cue_path, decoded], ["Input at this frame", "Input trajectory", "Decoded position"],
               loc="outside lower center", ncols=3, frameon=False)
    cell.plot(t,probe,color="#2266cc",lw=1)
    sample, = cell.plot(t[0],probe[0],"o",color="#2266cc",ms=4)
    cell.set(title="Cell with field center at zero",xlabel="Time from input crossing (ms)",ylabel="Firing rate (Hz)",
             xlim=(-1000,1000),ylim=(0,probe.max()*1.08))
    writer=FFMpegWriter(fps=30,codec="libx264",extra_args=["-pix_fmt","yuv420p"])
    with writer.saving(fig,str(out),127):
        for i,loc in enumerate(cue):
            cursor.set_xdata([t[i],t[i]])
            line.set_ydata(rate[i])
            pos.set_xdata([loc,loc])
            sample.set_data([t[i]], [probe[i]])
            writer.grab_frame()
    plt.close(fig)

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("build",type=Path,help="Completed build_web output directory")
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    matplotlib.rcParams["animation.ffmpeg_path"]=imageio_ffmpeg.get_ffmpeg_exe()
    atlas=a.build / "site/atlas/joint-study"
    regime_movie(atlas,a.output/"01-tracking-regimes.mp4")
    cell_movie(150,a.output/"02-bidirectional.mp4")
    cell_movie(152.5,a.output/"03-predominant-forward.mp4")
    shutil.copyfile(atlas/"t-maze-sweeps.mp4",a.output/"04-t-maze.mp4")
