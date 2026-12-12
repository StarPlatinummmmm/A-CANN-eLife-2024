"""Integration and cell classification for eLife Fig. 4g–h (Source Code 1, fig4gh.py)."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelmax, argrelmin, peak_prominences, peak_widths

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproductions/core"))
sys.path.insert(0, str(ROOT))
from linear_task import PrescribedLapTracking1D
from author.fig4.CANN_mod.CANN_1D.CANN_1D import CANN_1D

# Source Code 1, fig4gh.py lines 18–46. Both conditions use four laps,
# retain the second half and measure the rate before the next Euler update.
CELLS, WIDTH, TAU, TAU_V, DT = 512, 0.4, 3.0, 144.0, 0.3
GAIN_HZ, INHIBITION, AMPLITUDE = 5000.0, 5.0, 0.19
SPEED = WIDTH / TAU_V * 0.5
FIELD_RADIUS = 2.5 * WIDTH
LAPS = 4
CONDITIONS = {"bi": 150.0, "uni": 151.2}
SEED = 42
BLOCK_STEPS = 8192  # Drive blocks for the jitted pass, which bounds the retained history.

# fig4gh.py lines 80–216: smooth decoded displacement for 5 samples, drop
# the first two troughs, then count distinct peaks and valleys in phase bins.
DISPLACEMENT_SIGMA = 5
FIRST_TROUGH = 2
BIN_DEG = 0.5
PHASE_BINS = round(360 / BIN_DEG) + 1
PROFILE_SIGMA_BINS = 14
MIN_WIDTH_BINS, MIN_GAP_BINS, MIN_PROMINENCE = 60, 100, 0.05
PHASE_SHIFT_BINS = 310  # Display origin in Fig. 4g–h.


def verify_source(path):
    """Check the optional Source Code 1 argument accepted by earlier releases."""
    if path is not None:
        released = ROOT / "author/fig4/fig4gh.py"
        if (
            hashlib.sha256(path.read_bytes()).digest()
            != hashlib.sha256(released.read_bytes()).digest()
        ):
            raise ValueError(f"Source differs from the archived Fig. 4 script: {path}")


@dataclass
class Traversal:
    field_centers: np.ndarray
    positions: np.ndarray
    rates: np.ndarray
    phase_deg: np.ndarray
    cell_types: np.ndarray  # 1 = unimodal, 2 = bimodal, 0 = other


def count_modes(profile):
    peaks = argrelmax(profile)[0]
    if not len(peaks):
        return 0
    keep = (peak_widths(profile, peaks)[0] > MIN_WIDTH_BINS) & (
        peak_prominences(profile, peaks)[0] > MIN_PROMINENCE
    )
    peaks = peaks[keep]
    close = np.flatnonzero(np.diff(peaks) < MIN_GAP_BINS)
    weaker = np.where(
        profile[peaks[close]] < profile[peaks[close + 1]], close, close + 1
    )
    return len(peaks) - len(np.unique(weaker))


def classify(rates, phase_deg):
    bins = (phase_deg / BIN_DEG).astype(int)
    modes = []
    for rate in rates.T:
        hist = np.bincount(bins, weights=rate, minlength=PHASE_BINS)
        profile = gaussian_filter1d(hist, PROFILE_SIGMA_BINS)
        if profile.max() == 0:
            modes.append(0)
            continue
        profile /= profile.max()
        n = max(count_modes(profile), count_modes(-profile))
        modes.append(n if n in (1, 2) else 0)
    return np.asarray(modes)


def run_figure4(group, backend):
    m = CONDITIONS[group] * TAU / TAU_V
    x = np.arange(-np.pi, np.pi, 2 * np.pi / CELLS)
    kernel = np.roll(
        np.exp(-(x**2) / (2 * WIDTH**2)) / np.sqrt(2 * np.pi * WIDTH**2), CELLS // 2
    )
    steps = int(LAPS * 2 * np.pi / SPEED / DT)
    args = (CELLS, INHIBITION, m, kernel, TAU, TAU_V, True)
    if backend == "canns":
        from elife_canns import Figure4Ring

        net = Figure4Ring(*args, width=WIDTH)
        positions = PrescribedLapTracking1D(net.model, SPEED, DT, steps).positions
    elif backend == "numpy":
        net = CANN_1D(*args)
        positions = (SPEED * np.arange(steps) * DT) % (2 * np.pi) - np.pi
    else:
        raise ValueError(f"Unknown backend {backend}")

    warmup = steps // 2
    if backend == "canns":
        # One jitted pass per block; only the retained half is kept in memory.
        kept = []
        for start in range(0, steps, BLOCK_STEPS):
            stop = min(start + BLOCK_STEPS, steps)
            delta = np.abs(x - positions[start:stop, None])
            drives = AMPLITUDE * np.exp(-(np.minimum(delta, 2 * np.pi - delta)**2) / (4 * WIDTH**2))
            block = np.asarray(net.sampled_rates(drives))
            kept.append(block[max(0, warmup - start):])
        rates = np.concatenate(kept) * GAIN_HZ
    else:
        rates = np.empty((steps - warmup, CELLS))
        for step, cue in enumerate(positions):
            delta = np.abs(x - cue)
            distance = np.minimum(delta, 2 * np.pi - delta)
            net.update(AMPLITUDE * np.exp(-(distance**2) / (4 * WIDTH**2)), DT)
            if step >= warmup:
                rates[step - warmup] = net.r * GAIN_HZ

    positions = positions[warmup:]
    decoded = np.angle(rates @ np.exp(1j * x))
    relative = gaussian_filter1d(
        np.arcsin(np.sin(decoded - positions)), DISPLACEMENT_SIGMA
    )
    troughs = argrelmin(relative)[0]
    begin, stop = troughs[FIRST_TROUGH], troughs[-1 if len(troughs) % 2 else -2]
    rates, positions = rates[begin:stop], positions[begin:stop]
    widths = np.diff(np.r_[0, argrelmin(relative[begin:stop])[0], stop - begin])
    phases = np.concatenate(
        [np.round(np.arange(w) / w * 360 / BIN_DEG) * BIN_DEG for w in widths]
    )
    return Traversal(x, positions, rates, phases, classify(rates, phases))
