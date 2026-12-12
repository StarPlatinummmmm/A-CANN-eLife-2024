"""Sample spikes from the two released eLife Fig. 4 parameter runs on the compute server."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from figure4_backend import (
    BIN_DEG,
    CONDITIONS,
    DT,
    FIELD_RADIUS,
    PHASE_SHIFT_BINS,
    SEED,
    run_figure4,
    verify_source,
)

REPEATS = 512  # Poisson draws from the same rate trace per raster.
BIN = 10  # Histogram bin width in degrees.
EXAMPLE_FRACTIONS = (1 / 3, 2 / 3)  # Representative indices within each cell class.
# Descriptive mode detection on the expected, circular phase histogram.
MODE_SMOOTH_BINS = 1.5
MODE_PROMINENCE_FRACTION = 0.1
MODE_SEPARATION_BINS = 5


def collect(output, backend="canns"):
    rng = np.random.default_rng(SEED)
    out = {}
    for group, mode in [("uni", 1), ("bi", 2)]:
        env = run_figure4(group, backend)
        candidates = np.flatnonzero(env.cell_types == mode)
        if not len(candidates):
            out[group+"_candidate_count"] = 0
            continue
        phase = (env.phase_deg + PHASE_SHIFT_BINS * BIN_DEG) % 360
        for col, fraction in enumerate(EXAMPLE_FRACTIONS):
            neuron = int(candidates[int(len(candidates) * fraction)])
            rate = env.rates[:, neuron]
            distance = np.angle(
                np.exp(1j * (env.positions - env.field_centers[neuron]))
            )
            expected = rate * (DT / 1000) * REPEATS
            # Superposition of independent inhomogeneous Poisson realizations.
            sampled = rng.poisson(expected)
            phases = np.repeat(phase, sampled)
            pos = np.repeat(distance / FIELD_RADIUS, sampled)
            edges = np.arange(0, 361, BIN)
            hist = np.histogram(phases, edges)[0]
            np.testing.assert_equal(hist.sum(), sampled.sum())
            q = f"{group}{col}"
            out.update(
                {
                    q + "_pos": pos,
                    q + "_phase": phases,
                    q + "_hist": hist,
                    q + "_expected": np.histogram(phase, edges, weights=expected)[0],
                    q + "_cell": neuron,
                }
            )
            smooth = gaussian_filter1d(
                out[q + "_expected"], MODE_SMOOTH_BINS, mode="wrap"
            )
            peaks = find_peaks(
                np.tile(smooth, 3),
                prominence=MODE_PROMINENCE_FRACTION * np.ptp(smooth),
                distance=MODE_SEPARATION_BINS,
            )[0]
            modes = [
                int(i % len(smooth) * BIN + BIN / 2)
                for i in peaks
                if len(hist) <= i < 2 * len(hist)
            ]
            print(
                group,
                CONDITIONS[group],
                neuron,
                "spikes",
                hist.sum(),
                "maxima (degree)",
                modes,
                flush=True,
            )
        del env
    np.savez_compressed(output, **out, bin_deg=BIN, repeats=REPEATS, seed=SEED)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "script", type=Path, nargs="?", help="Legacy positional source path (optional)"
    )
    p.add_argument("out", type=Path)
    p.add_argument("--backend", choices=("canns", "numpy"), default="canns")
    args = p.parse_args()
    verify_source(args.script)
    collect(args.out, args.backend)
