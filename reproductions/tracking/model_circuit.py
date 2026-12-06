"""Draw the ring circuit, its recurrent weights, and the two feedback mechanisms."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np

GREEN = "#167669"
PURPLE = "#705685"
ORANGE = "#B65832"
INK = "#26343D"
CELLS = 12
WIDTH = 0.4
ANGLES = np.arange(CELLS) * 2 * np.pi / CELLS
RING = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
plt.rcParams.update({"font.size": 15, "axes.linewidth": 1.25, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "svg.fonttype": "path"})


def layout():
    fig, ax = plt.subplots(figsize=(5, 3.75))
    fig.subplots_adjust(left=.025, right=.975, top=.97, bottom=.03)
    return fig, ax


def orbit(ax):
    ax.set_aspect("equal")
    ax.set(xlim=(-1.55, 1.55), ylim=(-1.24, 1.24))
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor="#c9d9d4", lw=1.2))


def arrow(ax, start, end, color, *, curve=0, style="-|>", width=1.6, opacity=1):
    ax.add_patch(FancyArrowPatch(start, end, connectionstyle=f"arc3,rad={curve}",
                                 arrowstyle=style, mutation_scale=12, lw=width,
                                 color=color, alpha=opacity, shrinkA=0, shrinkB=0))


def cell(ax, xy, selected=False):
    ax.add_patch(Circle(xy, .069, lw=1.6, ec=GREEN,
                        fc=GREEN if selected else "#e3f0e9", zorder=4))


def ring():
    fig, ax = layout()
    orbit(ax)
    source = 3
    for offset in (-3, -2, -1, 1, 2, 3):
        target = (source + offset) % CELLS
        # Draw selected outgoing connections. Width varies monotonically with weight.
        delta = abs(offset) * 2 * np.pi / CELLS
        weight = np.exp(-delta**2 / (2 * WIDTH**2))
        arrow(ax, .944 * RING[source], .927 * RING[target], GREEN,
              curve=.24 * np.sign(offset), width=.65 + 4.8 * weight,
              opacity=.30 + .70 * np.sqrt(weight))
    for j, xy in enumerate(RING):
        cell(ax, xy, j == source)
    ax.text(0, -.17, "Local recurrent\nexcitation", ha="center", va="center",
            color=GREEN, fontsize=15)
    ax.text(.87, 1.12, "Position input", color=ORANGE, ha="center")
    arrow(ax, (.44, 1.12), (.09, 1.025), ORANGE, width=2)
    ax.text(-.15, 1.09, r"$E_j$", ha="right", color=GREEN)
    return fig


def matrix():
    n = 512
    x = np.arange(n) * 2 * np.pi / n
    distance = np.abs((x[:, None] - x[None, :] + np.pi) % (2 * np.pi) - np.pi)
    weights = np.exp(-distance**2 / (2 * WIDTH**2))
    np.testing.assert_allclose(weights, np.roll(weights, (1, 1), axis=(0, 1)), atol=2e-14)
    assert np.isclose(weights[-1, 0], weights[1, 0])
    cmap = LinearSegmentedColormap.from_list("weight", ["#163647", "#216466", "#65ABA0", "#F2E1A1"])
    fig, ax = plt.subplots(figsize=(5, 3.75), layout="constrained")
    half = np.pi / n
    im = ax.imshow(weights, origin="upper", extent=(-half, 2*np.pi-half, 2*np.pi-half, -half),
                   cmap=cmap, interpolation="nearest", vmin=0, vmax=1)
    ticks = [0, np.pi, 2*np.pi-half]
    ax.set(xticks=ticks, yticks=ticks, xticklabels=["0", "π", "2π"],
           yticklabels=["0", "π", "2π"], xlabel=r"Source position $x_j$",
           ylabel=r"Target position $x_i$")
    cb = fig.colorbar(im, ax=ax, shrink=.83, pad=.045, ticks=[0, .5, 1])
    cb.set_label(r"$J_{ij}/J_{\rm peak}$")
    return fig


def pool():
    fig, ax = layout()
    orbit(ax)
    for xy in RING:
        side = np.array([-xy[1], xy[0]])
        arrow(ax, .92*xy + .026*side, .36*xy + .026*side, GREEN, width=1.55)
        end = .91*xy - .034*side
        ax.plot(*np.vstack((.34*xy - .034*side, end)).T, color=PURPLE, lw=2.2)
        ax.plot(*np.vstack((end-.040*side, end+.040*side)).T, color=PURPLE, lw=2)
        cell(ax, xy)
    ax.add_patch(Circle((0, 0), .35, fc="#f4eaf6", ec=PURPLE, lw=1.6))
    for xy in [(-.13, .10), (0, .17), (.13, .10)]:
        ax.add_patch(Circle(xy, .043, fc=PURPLE))
    ax.text(0, -.09, "I pool", ha="center", va="center", fontsize=16, color=PURPLE)
    return fig


def adaptation():
    fig, ax = plt.subplots(figsize=(5, 3.75), layout="constrained")
    t = np.linspace(0, 6, 601)
    onset, offset = 1., 3.5
    # Exact response of tau_V dV/dt = -V + mU to a unit square pulse.
    v = 1 - np.exp(-np.clip(t-onset, 0, offset-onset))
    v *= np.exp(-np.maximum(t-offset, 0))
    ax.plot([0, onset, onset, offset, offset, 6], [0,0,1,1,0,0], color="#2266cc",
            lw=2.8, label=r"Cell drive $U_i/A$")
    ax.plot(t, v, color=ORANGE, lw=3.2, label=r"Adaptation $V_i/(mA)$")
    ax.set(xlim=(0,6), ylim=(-.04,1.65), yticks=[0,.5,1], xticks=[0,2,4,6],
           xlabel=r"Time $t/\tau_V$", ylabel="Normalized amplitude")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", frameon=False, fontsize=13, ncol=1, columnspacing=1)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    for name, draw in [("cann-ring", ring), ("ring-matrix", matrix),
                       ("inhibitory-pool", pool), ("cell-adaptation", adaptation)]:
        figure = draw()
        figure.savefig(directory / f"{name}.svg", facecolor="white")
        plt.close(figure)
