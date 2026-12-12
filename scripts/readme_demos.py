"""Render the two README loops from the website build's actual rate fields.

Usage: python scripts/readme_demos.py build/elife/site/atlas/joint-study assets
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.signal import find_peaks


WIDTH, HEIGHT = 720, 480
N_FRAMES, DURATION_MS = 62, 80
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions/tracking"))
from spatial_plots import CUE, FIGURE_STYLE, FIGURE_WIDTH, maze_geometry, plot_ring_cue, recorded_task

BLUE = "#2266cc"


def read_export(path):
    return json.loads(path.read_text().split("=", 1)[1].strip().rstrip(";"))


def demo_figure():
    # The README places the two loops side by side across a 210 mm figure.
    width = FIGURE_WIDTH / 2
    return plt.figure(figsize=(width, width*HEIGHT/WIDTH), dpi=WIDTH/width, layout="constrained")


def frame_image(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")


def linear_frames(atlas):
    series = read_export(atlas / "linear-trace-peak-times.js")
    positions = np.array(series["pos"])
    cue, center = np.array(series["input"]), np.array(series["center"])
    activity = np.array(series["activity"]) / 255
    peaks = find_peaks(center - cue, prominence=.1)[0]
    start, stop = peaks[len(peaks)//2:len(peaks)//2+3:2]
    segment = slice(start, stop+1)
    t = np.asarray(series["t"])[segment] - series["t"][start]
    fig = demo_figure()
    profile, path = fig.subplots(2, 1)
    x = np.linspace(-1.5, 1.5, 589)
    line, = profile.plot([], [], color=BLUE, lw=1.5)
    profile.axvline(0, color=CUE, ls="--", lw=1)
    profile.set(xlim=(x[0],x[-1]), ylim=(0,1.05), xlabel="Position relative to input (rad)",
                ylabel="Firing rate\n(normalized)")
    plot_ring_cue(path, t, cue[segment])
    path.plot(t, center[segment], color=BLUE, lw=1, label="Decoded position")
    path.set_ylim(min(cue[segment].min(),center[segment].min())-.08,
                  max(cue[segment].max(),center[segment].max())+.08)
    path.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    cursor = path.axvline(0, color="#46535b", lw=.8)
    try:
        for index in np.linspace(start, stop, N_FRAMES, endpoint=False):
            i = int(index)
            f = index - i
            loc = (1-f)*cue[i] + f*cue[i+1]
            r = (1-f)*activity[i] + f*activity[i+1]
            line.set_data(x, np.interp(x + loc, positions, r, period=2*np.pi))
            when = np.interp(index-start, np.arange(len(t)), t)
            cursor.set_xdata([when, when])
            yield frame_image(fig)
    finally:
        plt.close(fig)


def maze_frames(atlas):
    data = read_export(atlas / "maze-pair.js")
    start, stop = data["peaks"][0], data["peaks"][2]
    w, h, columns = data["width"], data["height"], data["columns"]
    with Image.open(atlas / "maze-pair-r.png") as image:
        sheet = image.convert("RGB")
    task, cue_x = maze_geometry()
    extent = (0, w, 0, h)
    np.testing.assert_equal(task.env.render_state()["extent"], extent)
    positions = np.column_stack((np.full(len(data["ms"]), cue_x), h-np.asarray(data["inputY"])))
    replay = recorded_task(task, data["ms"], positions)
    fig = demo_figure()
    ax = fig.subplots()
    # The task's agent draws the native maze boundary and both cue artists.
    replay.agent.plot_trajectory(ax=ax, framerate=None, style="scientific", color=CUE, agent_color=CUE,
                                 point_size=2, agent_marker_size=14, plot_head_direction=False, zorder=3)
    trail, tip = ax.collections
    path = np.vstack((trail.get_offsets(), tip.get_offsets()))
    tip.set_edgecolor("white")
    tip.set_linewidth(.6)
    tip.set_label("Position input")
    def rate_tile(i):
        x, y = i%columns*w, i//columns*h
        return sheet.crop((x,y,x+w,y+h))

    field = ax.imshow(rate_tile(start), origin="upper", extent=extent, interpolation="nearest")
    ax.set(xlim=(-2,w+2), ylim=(-2,h+2), title="")
    ax.set_axis_off()
    for x, label in ((0,"Left arm"), (w,"Right arm")):
        ax.text(x, h+2, label, va="bottom", ha="left" if x==0 else "right")
    ax.legend(loc="center right", bbox_to_anchor=(.40, .35), frameon=False)
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(cmap="jet"), ax=ax, orientation="horizontal",
                       fraction=.06, pad=.03, aspect=32, ticks=[0, .5, 1])
    bar.set_label("Normalized firing rate")
    try:
        for index in np.linspace(start, stop, N_FRAMES, endpoint=False):
            i = round(index)
            field.set_data(rate_tile(i))
            trail.set_offsets(path[start:i])
            tip.set_offsets(path[i:i+1])
            yield frame_image(fig)
    finally:
        plt.close(fig)


def save_gif(frames, destination, provenance):
    frames = list(frames)
    samples = Image.new("RGB", (180*8,120*((len(frames)+7)//8)), "white")
    for i, frame in enumerate(frames):
        samples.paste(frame.resize((180,120)), (180*(i%8),120*(i//8)))
    palette = samples.quantize(colors=192)
    indexed = [f.quantize(palette=palette,dither=Image.Dither.NONE) for f in frames]
    indexed[0].save(destination,save_all=True,append_images=indexed[1:],loop=0,
                    duration=DURATION_MS,disposal=1,optimize=False,comment=provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    provenance = (args.atlas / "simulation.json").read_bytes()
    plt.rcParams.update(FIGURE_STYLE)
    save_gif(linear_frames(args.atlas),args.output/"demo-linear-sweeps.gif",provenance)
    save_gif(maze_frames(args.atlas),args.output/"demo-tmaze-sweeps.gif",provenance)
