"""Re-integrate the 512-cell network from eLife fig2f.m and fig3cde.m."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks


SOURCES = {
    "fig2f.m": "0f35deb93685418684bf0c12a2aa3917e3454bf429251bbda4d55dc0dd3fbab6",
    "fig3cde.m": "a73fdeefcca91854db7f93565334da24f8b59cd49a42943c068d2b9256875bea",
}
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from linear_task import RingTracking1D, TrajectoryOnlyModel

DT = .3  # ms
RATE_SCALE_TO_HZ = 5000  # Fig. 3 display conversion from dimensionless rate to Hz.
RELATIVE_CUE_SPEED = 0.55  # Input speed in units of the characteristic velocity a/tau_v.
INITIAL_CUE_RAD = -5 * np.pi / 8  # Starting stimulus position on the periodic ring.
INPUT_AMPLITUDE = .19  # Gaussian cue amplitude in released fig2f.m and fig3cde.m.
PHASE_WRAP_BELOW_RAD = -1.5  # Released fig3cde.m display seam (rad); add a turn below it.


def integrate(mbar, gain, *, sample_activity=None, backend="canns"):
    n, a, tau, tau_v, k = 512, .4, 3, 144, 5
    speed = a / tau_v * RELATIVE_CUE_SPEED
    duration = 8 * np.pi / speed
    grid = np.linspace(-np.pi, np.pi, n + 1)[:-1]
    # In the original scripts gain=5 pairs with J0=1/5; gain=1 with J0=1.
    distance = np.minimum(grid - grid[0], np.pi - grid)
    kernel = np.exp(-distance**2 / (2 * a**2)) / (np.sqrt(2 * np.pi) * a * gain)
    basis = np.exp(1j * grid)
    m = mbar * tau / tau_v
    u, v, rate = (np.zeros(n) for _ in range(3))
    # Original left endpoints satisfy step*DT < duration, including a partial final interval.
    steps = int(np.ceil(duration / DT))
    if backend == "canns":
        import brainpy.math as bm
        from elife_canns import TrackingRing
        model = TrackingRing(kernel, k, m, tau, tau_v, DT, gain, width=a)
        model.A = INPUT_AMPLITUDE
        task = RingTracking1D(model, INITIAL_CUE_RAD, speed, DT, steps)
        task.get_data(progress_bar=False)
        # One jitted pass over the stimulus sequence replaces the per-step dispatch.
        rates = np.asarray(bm.for_loop(lambda i, stimulus: model.advance(stimulus)[1],
                                       (bm.arange(steps), task.data)))
    elif backend == "numpy":
        kernel_fft = np.fft.rfft(kernel)
        task = RingTracking1D(TrajectoryOnlyModel(), INITIAL_CUE_RAD, speed, DT, steps)
    else:
        raise ValueError(f"Unknown backend: {backend}")
    positions = task.positions
    trace = []
    for step in range(steps):
        time = step * DT
        loc = positions[step]
        if backend == "canns":
            rate = rates[step]
        else:
            stimulus_distance = np.abs(grid - loc)
            stimulus_distance = np.minimum(stimulus_distance, 2 * np.pi - stimulus_distance)
            stimulus = INPUT_AMPLITUDE * np.exp(-stimulus_distance**2 / (4 * a**2))
            recurrent = np.fft.irfft(kernel_fft * np.fft.rfft(rate), n=n)
            u += DT / tau * (-u - v + stimulus + recurrent)
            # Both figure scripts update V from the just-updated U, then rectify U.
            v += DT / tau_v * (-v + m * u)
            np.maximum(u, 0, out=u)
            squared = u**2
            rate = gain * squared / (1 + k * squared.sum())
        if time > duration * .75:
            center = np.angle(basis @ rate)
            if loc > np.pi - 4 * a and center < -np.pi + 4 * a:
                center += 2 * np.pi
            if center > np.pi - 4 * a and loc < -np.pi + 4 * a:
                center -= 2 * np.pi
            # MATLAB N/2 is zero-based index 255.
            if sample_activity is not None:
                sample_activity(len(trace), rate)
            trace.append((loc, center, rate[n // 2 - 1]))
    trace = np.asarray(trace)
    if not np.isfinite(trace).all():
        raise ArithmeticError("Non-finite activity in the eLife integration")
    return (np.arange(len(trace)) + 1) * DT, trace.T


def write_csv(path, columns, labels):
    np.savetxt(path, np.column_stack(columns), delimiter=",", header=labels, comments="", fmt="%.12g")


def figure2(out, backend):
    from spatial_plots import FIGURE_STYLE, FIGURE_WIDTH, plot_ring_cue

    time_ms, (stimulus, decoded, rate) = integrate(150, 5, backend=backend)
    # Fig. 2f shows the first fifteenth of the retained lap; export the whole lap.
    shown = slice(0, len(time_ms) // 15)
    offset = decoded - stimulus
    mean = offset[shown].mean()
    with plt.rc_context(FIGURE_STYLE):
        fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 2.5), constrained_layout=True)
        t = time_ms[shown]
        ax.plot(t, decoded[shown], label="Decoded")
        plot_ring_cue(ax, t, stimulus[shown], size=1)
        ax.plot(t, stimulus[shown] + mean, "k--", label="Mean offset")
        low, high = min(decoded[shown].min(), stimulus[shown].min()), max(decoded[shown].max(), stimulus[shown].max())
        pad = .05 * (high-low)
        ax.set(ylim=(low-pad, high+pad), xlabel="Time (s)", title="eLife Fig. 2f · oscillatory tracking")
        ax.xaxis.set_major_formatter(lambda ms, _: f"{ms/1000:g}")
        ax.legend(frameon=False)
        fig.savefig(out / "elife-fig2f.png", dpi=180)
        plt.close(fig)
    write_csv(out / "elife-fig2f.csv", [time_ms/1000, stimulus, decoded, rate],
              "time_since_retained_segment_s,input_rad,decoded_rad,probe_raw_rate")
    peaks = find_peaks(offset, prominence=.1)[0]
    if len(peaks) < 2:
        raise ArithmeticError("Too few oscillation peaks to report frequency")
    return {"m": 150/48, "stored_steps": len(time_ms), "shown_steps": len(offset[shown]),
            "displayed_mean_offset_rad": float(mean),
            "retained_frequency_hz": float(1000 / np.mean(np.diff(time_ms[peaks])))}


def figure3(out, backend):
    time_ms, (stimulus, decoded, rate) = integrate(145, 1, backend=backend)
    offset = decoded - stimulus
    troughs = find_peaks(-offset)[0]
    reference = find_peaks(offset, prominence=.1)[0]
    maxima = find_peaks(rate)[0]
    if min(len(reference), len(troughs), len(maxima)) < 2:
        raise ArithmeticError("Too few activity peaks for phase analysis")
    cycle_interval = np.diff(time_ms[troughs]).mean()
    cycle = (time_ms - time_ms[np.argmin(np.abs(stimulus))]) / cycle_interval
    nearest = reference[np.argmin(abs(maxima[:, None] - reference), axis=1)]
    raw = (maxima - nearest) * 2 * np.pi / np.diff(reference).mean() + np.pi / 2
    wrapped = np.where(raw < PHASE_WRAP_BELOW_RAD, raw + 2 * np.pi, raw)
    peak_cycles = cycle[maxima]
    write_csv(out / "elife-fig3cde.csv", [time_ms / 1000, cycle, stimulus, decoded, rate],
              "time_since_retained_segment_s,cycle,input_rad,decoded_rad,probe_raw_rate")
    write_csv(out / "elife-fig3e-peaks.csv", [maxima + 1, peak_cycles, rate[maxima], raw, wrapped],
              "matlab_index,cycle,probe_raw_rate,phase_raw_rad,phase_wrapped_rad")
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 6.8), constrained_layout=True)
    axes[0].plot(cycle, decoded)
    zero_peaks = find_peaks(-np.abs(decoded))[0]
    axes[0].scatter(cycle[zero_peaks], decoded[zero_peaks], s=7, color="k")
    axes[0].set(ylabel="Position (rad)", title="eLife Fig. 3c–e · position, rate and phase")
    axes[1].plot(cycle, rate * RATE_SCALE_TO_HZ)
    axes[1].scatter(peak_cycles, rate[maxima] * RATE_SCALE_TO_HZ, s=7, color="k")
    axes[1].set_ylabel("Firing rate (Hz)")
    for phase in (wrapped, wrapped + 2 * np.pi):
        axes[2].scatter(peak_cycles, phase, c=rate[maxima], cmap="viridis", s=13)
    axes[2].set(xlabel="Theta cycle", ylabel="Theta phase (rad)", xlim=(-12,8), ylim=(-2,4*np.pi))
    fig.savefig(out / "elife-fig3cde.png", dpi=180)
    plt.close(fig)
    return {"m": 145/48, "stored_steps": len(time_ms), "rate_peaks": len(maxima),
            "reference_peaks": len(reference), "mean_reference_period_ms": float(np.diff(time_ms[reference]).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Optional external eLife Source code 1 directory for provenance checks")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--backend", choices=("canns","numpy"), default="canns")
    args = parser.parse_args()
    if args.source_dir is not None:
        for name, expected in SOURCES.items():
            if hashlib.sha256((args.source_dir / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected version of {name}; compare it with Source code 1 before rerunning.")
    args.out.mkdir(parents=True, exist_ok=True)
    results = {"backend": args.backend, "source_sha256": SOURCES, "method": "Python port of figure-specific MATLAB update and decoding",
               "fig2f": figure2(args.out, args.backend), "fig3cde": figure3(args.out, args.backend)}
    (args.out / "elife-linear-metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
