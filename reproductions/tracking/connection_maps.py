"""Plot recurrent weights for an open linear track and the centerlines of a T-maze."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tmaze"))
from alternation import maze_mask


def maze_distances():
    mask = maze_mask(5) & maze_mask(10)
    row, col = 127, 191  # Junction on the centerlines of the 256-cell grid.
    stem = np.flatnonzero(mask[row] & (np.arange(mask.shape[1]) <= col))
    crossbar = np.flatnonzero(mask[:, col])
    # Central arm runs toward the junction, then each side arm runs outward.
    # In the movie's orientation increasing grid row points to the left arm.
    offsets = (col - stem, crossbar[crossbar > row] - row,
               row - crossbar[crossbar < row][::-1])
    sizes = [len(offset) for offset in offsets]
    radius = np.concatenate(offsets) * (2 * np.pi / mask.shape[0])
    arm = np.repeat(np.arange(3), sizes)
    same_arm = arm[:, None] == arm[None, :]
    distance = np.where(same_arm, abs(radius[:, None] - radius[None, :]),
                        radius[:, None] + radius[None, :])
    return distance, np.cumsum([0, *sizes])


def draw(out):
    plt.rcParams.update({"font.size": 14, "axes.linewidth": 1.3,
                         "font.family": "DejaVu Sans", "text.color": "#1c3736",
                         "axes.labelcolor": "#314a49", "xtick.color": "#415857",
                         "ytick.color": "#415857"})
    green = LinearSegmentedColormap.from_list("coupling", ["#e6efe9", "#88b8a5", "#247f73", "#165F58"])
    coord = np.linspace(-np.pi, np.pi, 512, endpoint=False)
    maze, edges = maze_distances()
    for name, distance, width in (("linear", abs(coord[:, None]-coord[None, :]), .4),
                                  ("tmaze", maze, .3)):
        weights = np.exp(-distance**2 / (2 * width**2))
        fig = plt.figure(figsize=(6.0, 4.9))
        ax = fig.add_axes([.23, .19, .58, .58 * 6 / 4.9])
        bar = fig.add_axes([.85, .27, .025, .55])
        if name == "linear":
            extent = (-np.pi, np.pi, -np.pi, np.pi)
            ticks = ([-np.pi, 0, np.pi], ["−π", "0", "π"])
            ax.set_xticks(*ticks)
            ax.set_yticks(*ticks)
            ax.set(xlabel="Source position (rad)", ylabel="Target position (rad)")
        else:
            extent = (0, edges[-1], 0, edges[-1])
            centers = (edges[:-1] + edges[1:]) / 2
            labels = ["Central\narm", "Left\narm", "Right\narm"]
            ax.set_xticks(centers, labels)
            ax.set_yticks(centers, labels)
            ax.set(xlabel="Source neuron", ylabel="Target neuron")
            for edge in edges[1:-1]:
                ax.axvline(edge, color="#677f79", lw=.85)
                ax.axhline(edge, color="#677f79", lw=.85)
        im = ax.imshow(weights, extent=extent, origin="lower", cmap=green,
                       interpolation="nearest", vmin=0, vmax=1)
        if name == "tmaze":
            ax.invert_yaxis()
        fig.colorbar(im, cax=bar, ticks=[0, .5, 1])
        bar.set_title(r"$J/J_{\rm peak}$", fontsize=13, pad=9)
        fig.savefig(out / f"weights-{name}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    draw(parser.parse_args().out)
