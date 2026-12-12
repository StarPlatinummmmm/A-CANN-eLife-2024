"""Finite-condition simulations for eLife Appendix 1, figures 7–10."""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks, periodogram

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproductions/tracking"))
from figure4_backend import CANN_1D, classify

OUT = ROOT / "build/reproduction/supplements"
DT = 0.3
TWO_PI = 2 * np.pi


def wrap(x):
    return (x + np.pi) % TWO_PI - np.pi


class FixedWeights:
    """Cache the Fourier transform of the unchanged, translation-invariant kernel."""

    def interact(self):
        conv = np.fft.irfftn(
            self.spectrum * np.fft.rfftn(self.r),
            s=self.r.shape,
            axes=tuple(range(self.r.ndim)),
        )
        return self.row_gain * conv


class Ring(FixedWeights, CANN_1D):
    pass


def simulate(
    *,
    dim=1,
    m,
    alpha,
    speed,
    tau=3.0,
    tau_v=144.0,
    laps=4,
    row_gain=1.0,
    read="all",
    dt=DT,
    duration_ms=None,
    keep_from=0.5,
    literal=False,
):
    """Use released Euler update. At step t, net.r is computed from U(t)."""
    if dim != 1:
        raise ValueError("Appendix 1 figures 7–9 use a one-dimensional ring.")
    n, a, k = 512, 0.4, 5.0
    x = np.arange(n) * TWO_PI / n - np.pi
    kernel = np.exp(-(wrap(x + np.pi) ** 2) / (2 * a * a)) / (np.sqrt(2 * np.pi) * a)
    model_class = CANN_1D if literal else Ring
    model = model_class(n, k, m, kernel, tau, tau_v, True)
    model.spectrum = np.fft.rfftn(kernel)
    model.row_gain = row_gain
    direction = np.exp(1j * x)
    steps = int((duration_ms or laps * TWO_PI / speed) / dt)
    start = int(steps * keep_from)
    t = np.arange(start, steps) * dt
    cue = wrap(-np.pi + speed * t)
    offset, total = np.empty((2, len(t)))
    columns = {"all": n, "probe": 1, "sum": 0}[read]
    rates = np.empty((len(t), columns))
    for step in range(steps):
        pos = wrap(-np.pi + speed * step * dt)
        stimulus = alpha * np.exp(-(wrap(x - pos) ** 2) / (4 * a * a))
        model.update(stimulus, dt)
        if step < start:
            continue
        j = step - start
        r = model.r
        offset[j] = wrap(np.angle(r @ direction) - pos)
        total[j] = r.sum()
        if read == "probe":
            rates[j, 0] = r[n // 2]
        elif read == "all":
            rates[j] = r
    if not all(np.isfinite(arr).all() for arr in (offset, total, rates)):
        raise FloatingPointError("Nonfinite network output")
    return {
        "t": t,
        "cue": cue,
        "offset": offset,
        "y": np.zeros_like(t),  # Transverse coordinate in the saved trace format.
        "total": total,
        "rates": rates,
        "x": x,
        "kernel": kernel,
    }


def cycles(run):
    # Standard Fig. 4 readout: increasing phase between successive offset minima.
    t, d = run["t"], run["offset"]
    idx = find_peaks(-d, prominence=0.05)[0]
    if len(idx) < 3:
        return slice(0, 0), np.array([]), {"cycles": 0, "hz": None}
    use = slice(idx[0], idx[-1])
    phase = np.interp(t[use], t[idx], np.arange(len(idx)) * 360.0) % 360
    return (
        use,
        phase,
        {"cycles": int(len(idx) - 1), "hz": 1000 / np.mean(np.diff(t[idx]))},
    )


def map_rates(cue, phase, rates, centers, radius):
    # Rate-weighted joint mass. Phase wraps; physical field edges do not.
    hist = np.zeros((72, 60))
    pi = np.minimum((phase / 5).astype(int), 71)
    for center, rate in zip(centers, rates.T, strict=True):
        p = wrap(cue - center) / radius
        keep = np.abs(p) < 1
        xi = ((p[keep] + 1) * 30).astype(int).clip(0, 59)
        hist += np.bincount(
            pi[keep] * 60 + xi, weights=rate[keep], minlength=4320
        ).reshape(72, 60)
    hist = gaussian_filter(hist, (2, 2), mode=("wrap", "nearest"))
    if hist.sum() == 0:
        return hist, None
    hist /= hist.sum()
    xpos = (np.arange(60) + 0.5) / 30 - 1
    ridge = hist @ xpos / np.maximum(hist.sum(1), 1e-30)
    # Position change per half-cycle, measured away from turning points.
    means = [float(ridge[s : s + 4].mean()) for s in (4, 28, 40, 64)]
    return hist, [means[1] - means[0], means[3] - means[2]]


def capture(run, store, name, stride=5):
    for key in ("t", "cue", "offset", "y", "total"):
        store[name + key] = run[key][::stride]
    _, _, metric = cycles(run)
    metric.update(
        offset_min=float(run["offset"].min()),
        offset_max=float(run["offset"].max()),
        max_abs_y=float(np.abs(run["y"]).max()),
    )
    return metric


def fig7(store):
    metrics = {}
    for name, m in [("fig3", 145 / 48), ("fig4", 150 / 48), ("fig4bdf", 152.5 / 48)]:
        run = simulate(m=m, alpha=0.19, speed=0.4 / 144 * 0.55, read="sum")
        metric = capture(run, store, name)
        hz = 5000 * run["total"]
        dt = np.diff(run["t"][:2])[0]
        freq, power = periodogram(hz, fs=1000 / dt, window="hann")
        mode = np.argmax(power[1:]) + 1
        metric.update(
            m=m,
            sum_hz_min=hz.min(),
            sum_hz_max=hz.max(),
            spectral_hz=freq[mode],
            spectral_bin_hz=freq[1],
            theta_power_fraction=power[(freq >= 4) & (freq <= 12)].sum()
            / power[1:].sum(),
        )
        metrics[name] = metric
    return metrics


def fig8(store):
    metrics = {}
    for name, m in [("fig3", 145 / 48), ("fig4", 150 / 48)]:
        for seed in (0, 87055, 87056, 87057):
            tag = f"{name}_{seed}_"
            gain = np.ones(512)
            if seed:
                z = np.random.default_rng(seed).standard_normal(512)
                gain += 0.1 * (z - z.mean()) / z.std()
            run = simulate(m=m, alpha=0.19, speed=0.4 / 144 * 0.55, row_gain=gain)
            use, phase, _ = cycles(run)
            metric = capture(run, store, tag)
            rr = run["rates"][use]
            labels = (
                classify(rr, np.round(phase * 2) / 2) if len(rr) else np.zeros(512, int)
            )
            store[tag + "gain"] = gain
            store[tag + "labels"] = labels
            metric.update(
                m=m,
                seed=seed,
                gain_std=gain.std(),
                counts=np.bincount(labels, minlength=3).tolist(),
            )
            for mode in (1, 2):
                sel = labels == mode
                density, shifts = map_rates(
                    run["cue"][use], phase, rr[:, sel], run["x"][sel], 1.0
                )
                store[tag + str(mode)] = density
                metric[f"half_cycle_displacements_{mode}"] = shifts
            metrics[tag[:-1]] = metric
    return metrics


def fig9_conditions(store, dt):
    metrics = {}
    for name, speed in [("physical", 0.0015), ("scaled", 0.4 / 480 * 0.55)]:
        if dt != DT:
            name += "_dt1"
        run = simulate(
            m=6, alpha=0.3, tau=10, tau_v=480, speed=speed, laps=8, read="probe", dt=dt
        )
        metric = capture(run, store, name)
        use, phase, _ = cycles(run)
        density, shifts = map_rates(
            run["cue"][use], phase, run["rates"][use], [0.0], 1.0
        )
        store[name + "map"] = density
        store[name + "probe"] = run["rates"][::5, 0]
        metric.update(
            speed_rad_ms=speed,
            dt_ms=dt,
            probe_half_cycle_displacements=shifts,
            probe_modes=int(classify(run["rates"][use], np.round(phase * 2) / 2)[0])
            if len(phase)
            else None,
        )
        metrics[name] = metric
    return metrics


def fig9(store):
    return {**fig9_conditions(store, DT), **fig9_conditions(store, 1.0)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=int, choices=[7, 8, 9, 10])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from weak import fig10

    cache = {}
    metrics = {7: fig7, 8: fig8, 9: fig9, 10: fig10}[args.figure](cache)
    np.savez_compressed(args.out / f"fig{args.figure}-data.npz", **cache)
    metadata = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "figure": args.figure,
        "metrics": metrics,
    }
    (args.out / f"fig{args.figure}-metrics.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
