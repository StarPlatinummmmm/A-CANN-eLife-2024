"""Render the measured grid in the coordinate orientation of the interactive Fig. 2g."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def render(table, out):
    data = json.loads(table.read_text())
    labels = data["state_labels"]
    grid = np.array(data["state"]).T
    palette = {
        "smooth": "#d6eaf4",
        "oscillatory": "#df9e43",
        "traveling": "#676c93",
        "unconverged": "#c53b42",
        "unclassified": "#8b8176",
        "silent": "#ececec",
    }
    with plt.rc_context(
        {"font.size": 8, "svg.fonttype": "none", "svg.hashsalt": "fig2g-study"}
    ):
        fig = plt.figure(figsize=(4.1, 3.6))
        # The web overlay uses these same fractional plot bounds and data limits.
        ax = fig.add_axes([0.17, 0.26, 0.80, 0.69])
        ax.pcolormesh(
            data["alpha"],
            data["m"],
            grid,
            cmap=ListedColormap([palette[k] for k in labels]),
            vmin=-0.5,
            vmax=len(labels) - 0.5,
            shading="nearest",
            rasterized=True,
        )
        ax.set(
            xlim=(0.0495, 0.1605),
            ylim=(0.895, 1.805),
            xlabel="Input strength, α",
            ylabel="Adaptation strength, m",
        )
        ax.axhline(1.35, ls="--", lw=0.8, color="#333")
        handles = [
            Patch(color=palette[k], label=k.capitalize())
            for i, k in enumerate(labels)
            if (grid == i).any()
        ]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
        fig.savefig(out, dpi=220, metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--table", type=Path, default=ROOT / "reference/phase-map.json"
    )
    a = p.parse_args()
    render(a.table, a.out)
