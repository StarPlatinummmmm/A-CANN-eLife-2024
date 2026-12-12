"""Draw the four publication-width plates using only the saved measurements."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import periodogram

OUT = Path(__file__).resolve().parents[2] / "build/reproduction/supplements"
BLUE, RED, GREEN = "#23629a", "#b5442d", "#23745f"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "lines.linewidth": 1.15,
        "legend.frameon": False,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    }
)


def plate(rows):
    fig, axes = plt.subplots(rows, 2, squeeze=False, figsize=(210 / 25.4, rows * 2.25))
    fig.subplots_adjust(
        left=0.10,
        right=0.935,
        bottom=0.23 / rows,
        top=1 - 0.18 / rows,
        wspace=0.37,
        hspace=0.65,
    )
    for letter, ax in zip("ABCDEFGH", axes.flat):
        box = ax.get_position()
        fig.text(
            box.x0 - 0.085,
            box.y1 + 0.055 / rows,
            letter,
            fontsize=11,
            fontweight="bold",
        )
    return fig, axes.ravel()


def trajectory(ax, data, tag, seconds, title):
    t, cue = data[tag + "t"], np.unwrap(data[tag + "cue"])
    # Re-zero ring coordinates at a retained passage through -2 rad.
    i = int(np.argmin(np.abs(data[tag + "cue"][: len(t) // 2] + 2)))
    take = slice(i, np.searchsorted(t, t[i] + seconds * 1000))
    p = cue[take] - cue[i] + data[tag + "cue"][i]
    ax.plot(
        (t[take] - t[i]) / 1000,
        p + data[tag + "offset"][take],
        color=BLUE,
        label="Bump",
    )
    ax.plot((t[take] - t[i]) / 1000, p, color="0.2", label="Input", ls="--")
    ax.set(xlabel="Time from window start (s)", ylabel="Position (rad)", title=title)
    ax.legend(loc="upper left", ncol=2, handlelength=1.3)


def heat(ax, density, title):
    img = ax.imshow(
        density,
        extent=(-1, 1, 0, 360),
        origin="lower",
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
        vmin=0,
    )
    ax.set(
        xlabel="Position in field (radii)",
        ylabel="Theta phase (°)",
        title=title,
        yticks=[0, 90, 180, 270, 360],
    )
    # The color scale stays outside the data rectangle without changing its height.
    cb = ax.figure.colorbar(
        img, cax=ax.inset_axes([1.025, 0.15, 0.025, 0.70]), ticks=[0, density.max()]
    )
    cb.ax.set_yticklabels(["0", f"{density.max():.1e}"], rotation=90, va="center")
    cb.ax.tick_params(pad=1, length=1)


def fig7(d, m, folder):
    fig, (a, b, c, e) = plate(2)
    for tag, color in zip(("fig3", "fig4", "fig4bdf"), (GREEN, BLUE, RED)):
        t = d[tag + "t"]
        hz = d[tag + "total"] * 5000
        keep = t - t[0] <= 1000
        a.plot((t[keep] - t[0]) / 1000, hz[keep], color=color, lw=0.85)
        f, p = periodogram(hz, fs=1000 / (t[1] - t[0]), window="hann")
        b.plot(f, p / p[1:].max(), label=f"m = {m[tag]['m']:.3f}", color=color)
    a.set(
        xlabel="Time from retained window (s)",
        ylabel="Summed firing rate (Hz)",
        title="Population firing",
    )
    b.set(
        xlim=(0, 40),
        xlabel="Frequency (Hz)",
        ylabel="Power / peak power",
        title="Population rate spectrum",
    )
    b.axvspan(4, 12, color="0.9", zorder=-2)
    b.legend(loc="upper right")
    ref = np.genfromtxt(folder / "fig7-reference.csv", delimiter=",", names=True)
    for ax, scale in [(c, 1000), (e, 5000)]:
        ax.plot(
            ref["paper_time_ms"] / 1000,
            ref["paper_median_stroke_hz"],
            label="Published trace",
            color="0.25",
            lw=1.8,
        )
        ax.plot(
            ref["paper_time_ms"] / 1000,
            ref[f"fig4bdf_x{scale}"],
            label="Simulation",
            color=RED,
            lw=0.9,
            ls="--",
        )
        ax.set(
            xlabel="Time (s)",
            ylabel="Population firing (Hz)",
            title=f"Fig. 4bdf setting · sum × {scale}",
        )
        ax.set_ylim(
            0,
            1.29
            * max(ref["paper_median_stroke_hz"].max(), ref[f"fig4bdf_x{scale}"].max()),
        )
        ax.legend(ncol=2, loc="upper center")
    return fig


def fig8(d, m):
    fig, (a, b, c, e) = plate(2)
    tag = "fig4_87055_"
    gain = d[tag + "gain"]
    labels = d[tag + "labels"]
    x = np.arange(512) * 2 * np.pi / 512 - np.pi
    for kind, color, name in [(1, RED, "Unimodal"), (2, BLUE, "Bimodal")]:
        ids = np.flatnonzero(labels == kind)
        if not len(ids):
            continue
        for i, cell in enumerate(
            ids[np.linspace(0, len(ids) - 1, min(8, len(ids)), dtype=int)]
        ):
            dist = (x - x[cell] + np.pi) % (2 * np.pi) - np.pi
            a.plot(
                x,
                gain[cell]
                * np.exp(-(dist**2) / (2 * 0.4**2))
                / (np.sqrt(2 * np.pi) * 0.4),
                color=color,
                lw=0.65,
                label=name if i == 0 else None,
            )
    a.set(
        xlim=(-np.pi, np.pi),
        xlabel="Presynaptic position (rad)",
        ylabel="Incoming weight",
        title="Sampled cells, colored by measured class",
    )
    a.set_ylim(0, 1.28 * a.get_ylim()[1])
    a.legend(loc="upper center", ncol=2)
    trajectory(b, d, tag, 0.32, "Heterogeneous ring · m = 3.125")
    for ax, k, label in [(c, 2, "Bimodal"), (e, 1, "Unimodal")]:
        n = np.count_nonzero(labels == k)
        if n:
            heat(ax, d[tag + str(k)], f"{label} cells (n = {n})")
        else:
            ax.text(
                0.5, 0.5, "No cells in this class", ha="center", transform=ax.transAxes
            )
            ax.set_title(label + " cells (n = 0)")
    return fig


def fig9(d, m):
    fig, axes = plate(4)
    for i, (tag, name) in enumerate(
        [
            (k, "Fixed physical speed" if "physical" in k else "Fixed relative speed")
            for k in ("physical", "scaled", "physical_dt1", "scaled_dt1")
        ]
    ):
        trajectory(
            axes[2 * i],
            d,
            tag,
            1,
            name + f" · {m[tag]['speed_rad_ms'] * 1000:.3f} rad/s",
        )
        heat(
            axes[2 * i + 1],
            d[tag + "map"],
            f"Single cell at x = 0 · Euler step {m[tag]['dt_ms']:g} ms",
        )
    return fig


def fig10(d, m):
    fig, (a, b, c, e) = plate(2)
    base = m[:21]
    for ax, ad in [(a, 0.0), (b, 0.1)]:
        result = next(r for r in base if r["m"] == ad and r["alpha"] == 0.02)
        t = d["t"]
        speed = result["speed_rad_ms"]
        take = t - t[0] <= 1000
        pos = -5 * np.pi / 8 + (t[take] + 0.3) * speed
        pos -= np.floor((pos[0] + np.pi) / (2 * np.pi)) * 2 * np.pi
        ax.plot(
            (t[take] - t[0]) / 1000,
            pos + d[f"a0.02_m{ad}"][take],
            label="Bump",
            color=BLUE,
        )
        ax.plot((t[take] - t[0]) / 1000, pos, label="Input", ls="--", color="0.2")
        ax.set(
            xlabel="Time from retained window (s)",
            ylabel="Position (rad)",
            title=f"m = {ad:g} · mean offset {result['offset_mean_rad']:+.3f} rad",
        )
        ax.legend(loc="upper left", ncol=2)
    states = {
        "delayed": (BLUE, "o"),
        "anticipative": (GREEN, "s"),
        "oscillatory": (RED, "^"),
        "traveling": ("#8259a3", "D"),
    }
    for kind, (color, marker) in states.items():
        subset = [r for r in base if r["state"] == kind]
        if subset:
            c.scatter(
                [r["m"] for r in subset],
                [r["alpha"] for r in subset],
                s=23,
                c=color,
                marker=marker,
                label=kind.capitalize(),
            )
    c.set(
        xlabel="Adaptation strength m",
        ylabel="Input strength α",
        title="Sampled weak-adaptation states",
        yticks=[0.006, 0.012, 0.02],
        ylim=(0.003, 0.027),
    )
    c.legend(loc="upper left", ncol=2, columnspacing=1, handletextpad=0.25, borderpad=0)
    for ad, color in [(0.0, BLUE), (0.1, RED)]:
        sub = [r for r in m[21:] if r["m"] == ad]
        e.plot(
            [r["speed_rad_ms"] * 1000 for r in sub],
            [r["offset_mean_rad"] for r in sub],
            "o-",
            color=color,
            label=f"m = {ad:g}",
        )
    e.axhline(0, color="0.6", lw=0.65)
    e.set(
        xlabel="Input speed (rad/s)",
        ylabel="Mean offset (rad)",
        title="Speed dependence at α = 0.02",
    )
    e.legend(loc="center left", ncol=2)
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    renderers = {7: fig7, 8: fig8, 9: fig9, 10: fig10}
    p.add_argument("figures", type=int, nargs="*", metavar="{7,8,9,10}")
    args = p.parse_args()
    for n in args.figures:
        if n not in renderers:
            p.error(f"Unsupported appendix figure {n}. Choose from 7, 8, 9, 10.")
    for n in args.figures or renderers:
        with np.load(args.out / f"fig{n}-data.npz") as data:
            metrics = json.loads((args.out / f"fig{n}-metrics.json").read_text())[
                "metrics"
            ]
            draw = renderers[n]
            fig = draw(data, metrics, args.out) if n == 7 else draw(data, metrics)
            fig.savefig(args.out / f"fig{n}.pdf")
            plt.close(fig)
