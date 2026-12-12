"""Generate Fig. 4 example firing traces and population phase–position maps."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import find_peaks
from figure4_backend import (
    BIN_DEG,
    CELLS,
    CONDITIONS,
    FIELD_RADIUS,
    PHASE_BINS,
    PHASE_SHIFT_BINS,
    SEED,
    run_figure4,
    classify,
    verify_source,
)

# fig4gh.py pools fields at one neuron spacing and smooths across 13 phase
# bins and seven spatial bins before normalizing the probability map.
MAP_SMOOTHING = (13, 7)
EXAMPLE_RANK = 120  # Zero-based example index in the released panel script.


def phase_position_map(trial, cells=None, samples=slice(None)):
    """Preserve the original pooled map and permit held-out, class-specific fields."""
    if cells is None:
        cells = np.arange(len(trial.field_centers))
    positions = trial.positions[samples]
    spacing = 2 * np.pi / CELLS
    bins = int(2 * FIELD_RADIUS / spacing) + 1
    mass = np.zeros((PHASE_BINS, bins))
    phase = (trial.phase_deg[samples] / BIN_DEG).astype(int)
    for cell in cells:
        position, rate = trial.field_centers[cell], trial.rates[samples, cell]
        relative = np.angle(np.exp(1j * (positions - position)))
        keep = np.abs(relative) < FIELD_RADIUS
        # The released my_round_n uses int(1/spacing) for its rounding grid.
        resolution = int(1 / spacing)
        offsets = np.rint((relative[keep] + FIELD_RADIUS) * resolution) / resolution
        indices = (offsets / spacing).astype(int)
        np.add.at(mass, (phase[keep], indices), rate[keep])
    cycle = np.vstack((mass[:-1], mass))
    density = gaussian_filter(np.roll(cycle, PHASE_SHIFT_BINS, axis=0), MAP_SMOOTHING)[
        :PHASE_BINS
    ]
    return density / density.sum() if density.sum() else np.full_like(density, np.nan)


def held_out_map(trial, mode):
    # Split at the ring seam between retained laps. Both laps are truncated
    # to complete theta cycles by run_figure4. The same network generated both.
    seams = np.flatnonzero(np.diff(trial.positions) < -np.pi) + 1
    if len(seams) != 1:
        return None, None
    split = seams[0]
    labels = classify(trial.rates[:split], trial.phase_deg[:split])
    selected = np.flatnonzero(labels == mode)
    return phase_position_map(trial, selected, slice(split, None)), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", type=Path, help="Legacy source path (optional)")
    parser.add_argument("--backend", choices=("canns", "numpy"), default="canns")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_source(args.script)
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )
    args.output.mkdir(parents=True, exist_ok=False)
    arrays, counts = {}, {}
    for index, (group, mode) in enumerate([("bi", 2), ("uni", 1)]):
        trial = run_figure4(group, args.backend)
        pool = np.flatnonzero(trial.cell_types == mode)
        cell = int(pool[min(EXAMPLE_RANK, len(pool)-1)]) if len(pool) else None
        held, labels = held_out_map(trial, mode)
        arrays[f"{group}_matched_phase_map"] = phase_position_map(trial, pool)
        if labels is not None:
            arrays[f"{group}_training_labels"] = labels
            arrays[f"{group}_held_out_phase_map"] = held
        density = phase_position_map(trial)
        counts[group] = {
            "mbar": CONDITIONS[group],
            "example": cell,
            "other": int((trial.cell_types == 0).sum()),
            "held_out_cells": int((labels == mode).sum()) if labels is not None else None,
            "unimodal": int((trial.cell_types == 1).sum()),
            "bimodal": int((trial.cell_types == 2).sum()),
        }
        arrays.update(
            {
                f"{group}_cell_types": trial.cell_types,
                f"{group}_phase_map": density,
                f"{group}_phase_deg": trial.phase_deg,
                f"{group}_positions": trial.positions,
                f"{group}_example_hz": trial.rates[:, cell] if cell is not None else np.array([]),
            }
        )
        if cell is None:
            continue
        # Show one field traversal around the nearest visit to the example cell.
        offset = np.angle(np.exp(1j * (trial.positions - trial.field_centers[cell])))
        visits = find_peaks(-np.abs(offset))[0]
        center = visits[np.argmin(np.abs(visits - len(offset) // 2))]
        period_steps = np.mean(np.diff(np.flatnonzero(np.diff(trial.phase_deg) < 0)))
        window = np.flatnonzero(np.abs(offset) < FIELD_RADIUS)
        visit = next(
            part
            for part in np.split(window, np.where(np.diff(window) > 1)[0] + 1)
            if center in part
        )
        padding = round(
            1.5 * period_steps
        )  # Source Code 1 shows 1½ cycles on each side.
        excerpt = np.arange(
            max(0, visit[0] - padding), min(len(offset), visit[-1] + padding + 1)
        )
        # The two phase limits are the extrema of the smoothed ridge in Fig. 4g–h.
        ridge = gaussian_filter1d(
            np.argmax(density, axis=1).astype(float), MAP_SMOOTHING[1]
        )
        low, high = sorted([int(ridge.argmin()), int(ridge.argmax())])
        arrays[f"{group}_phase_limits_deg"] = np.asarray([low, high]) * BIN_DEG
        for panel in range(2):
            if panel == 0:
                fig, ax = plt.subplots(figsize=(210 / 25.4, 2.5), layout="constrained")
                ax.plot((excerpt - center) / period_steps, trial.rates[excerpt, cell])
                ax.set(
                    xlabel="Theta cycles from field center", ylabel="Firing rate (Hz)"
                )
            else:
                fig, (full, detail) = plt.subplots(
                    2,
                    figsize=(210 / 25.4, 5),
                    height_ratios=(3, 1),
                    layout="constrained",
                )
                full.set_title(
                    f"All-cell (Source Code 1) · {len(trial.field_centers)} cells · "
                    f"m̄ = {CONDITIONS[group]:g}",
                    fontsize=8,
                )
                im = full.imshow(
                    density, cmap="jet", origin="lower", aspect="auto", extent=(-1, 1, 0, 360)
                )
                full.hlines(
                    [low * BIN_DEG, high * BIN_DEG],
                    -1,
                    1,
                    linestyle="--",
                    color="white",
                )
                detail.imshow(
                    density[low : high + 1],
                    origin="lower",
                    aspect="auto",
                    extent=(-1, 1, low * BIN_DEG, high * BIN_DEG),
                    cmap="jet",
                )
                full.set_ylabel("Theta phase (°)")
                detail.set(
                    xlabel="Position relative to field center (field radii)",
                    ylabel="Theta phase (°)",
                )
                fig.colorbar(im, ax=[full, detail], label="Probability per bin")
            fig.savefig(
                args.output / f"figure-{2 * index + panel + 1:02d}.png", dpi=135
            )
            plt.close(fig)
    np.savez_compressed(args.output / "panel-data.npz", **arrays)
    (args.output / "complete.json").write_text(
        json.dumps(dict(backend=args.backend, seed=SEED, conditions=counts), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
