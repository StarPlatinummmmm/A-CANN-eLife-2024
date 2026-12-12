"""Crop the published eLife Figure 2g and export matching ring-model trajectories."""
import argparse
from alpha_slice import simulate, write_frames
from spatial_plots import FIGURE_WIDTH, FIGURE_STYLE, plot_ring_cue
import pymupdf
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def crop_model(pdf, directory):
    with pymupdf.open(pdf) as document:
        page = document[3]
        if "Figure 2. The network architecture and tracking dynamics" not in page.get_text():
            raise ValueError("Expected the model schematic on page 4")
        page.get_pixmap(matrix=pymupdf.Matrix(6, 6), clip=(42, 60, 220, 208)).save(directory / "elife-fig2a.png")


def crop_panel(pdf, directory):
    with pymupdf.open(pdf) as document:
        page = document[3]
        if "Figure 2. The network architecture and tracking dynamics" not in page.get_text():
            raise ValueError("Expected Figure 2 on page 4 of the Version of Record")
        # PDF points. Keep panel g, including its original labels and frequency scale.
        crop = pymupdf.Rect(42, 348, 214, 496)
        image = page.get_pixmap(matrix=pymupdf.Matrix(6, 6), clip=crop)
        image.save(directory / "elife-fig2g.png")


@plt.rc_context(FIGURE_STYLE)
def poster(data, directory, choice=0, filename="elife-fig2g-poster.png"):
    idx = 70
    x = np.linspace(*data["x"],len(data["u"][0][0]))
    u = np.array(data["u"][choice][idx]) * data["uMax"]/255
    cue = np.array(data["input"])
    distance = (x-cue[idx]+np.pi)%(2*np.pi)-np.pi
    fig, (profile, history) = plt.subplots(2,1,figsize=(FIGURE_WIDTH/2,3.3),layout="constrained")
    drive, = profile.plot(x,u,color="#2266cc")
    stimulus, = profile.plot(x,data["alpha"][choice]*np.exp(-distance**2/(4*data["width"]**2)),"--",color="#b65832")
    profile.set(xlim=(-np.pi,np.pi),ylabel="Amplitude",xlabel="Ring position (rad)")
    t = np.arange(idx+1)*data["stepMs"]
    cue_path = plot_ring_cue(history, t, cue[:idx+1])
    peaks = x[data["peakIndex"][choice]][:idx+1]
    for segment in np.split(np.arange(idx+1), np.flatnonzero(abs(np.diff(peaks))>np.pi)+1):
        peak, = history.plot(t[segment],peaks[segment],color="#2266cc")
    fig.legend([drive, peak, stimulus, cue_path], ["Network drive", "Network peak", "Input drive", "Position input"],
               loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(directory/filename,dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path,nargs="?")
    parser.add_argument("directory",type=Path)
    parser.add_argument("--backend", choices=("canns", "numpy"), default="canns")
    args=parser.parse_args()
    if args.pdf:
        crop_model(args.pdf,args.directory)
        crop_panel(args.pdf,args.directory)
    data=simulate(backend=args.backend)
    write_frames(data,args.directory/"elife-fig2g-frames.js")
    poster(data,args.directory)
    poster(data,args.directory,choice=1,filename="elife-fig2g-intermediate.png")
