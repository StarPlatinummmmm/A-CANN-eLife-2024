"""Appendix 1 Fig. 10: restricted low-alpha/m samples, using omega_simulate.m."""

import numpy as np


def weak_point(alpha, m, speed=4.36 / 3 * 1e-3, tau=3.0):
    dt, a = 0.3, 0.4
    x = np.arange(512) * 2 * np.pi / 512 - np.pi
    basis = np.exp(1j * x)
    kernel = np.fft.rfft(
        np.roll(np.exp(-x * x / (2 * a * a)) / (5 * np.sqrt(2 * np.pi) * a), 256)
    )
    u, v, rate = np.zeros((3, 512))
    steps = int(27000 / dt)
    start = int(4500 / dt) - 1  # MATLAB checkpoint:end, one-based
    offset = np.empty(steps - start)
    t = np.arange(start, steps) * dt
    loc = -5 * np.pi / 8
    for step in range(steps):
        loc = (loc + speed * dt + np.pi) % (2 * np.pi) - np.pi
        d = np.abs(x - loc)
        d = np.minimum(d, 2 * np.pi - d)
        cue = alpha * np.exp(-d * d / (4 * a * a))
        du = dt / tau * (-u + np.fft.irfft(kernel * np.fft.rfft(rate)) - v + cue)
        v += dt / 144 * (-v + m * u)  # omega_simulate uses OLD U.
        u = np.maximum(u + du, 0.0)
        sq = u * u
        rate = 5 * sq / (1 + 5 * sq.sum())
        if step >= start:
            center = np.angle(rate @ basis)
            if loc > np.pi - 2 * a and center < -np.pi + 2 * a:
                center += 2 * np.pi
            if center > np.pi - 2 * a and loc < -np.pi + 2 * a:
                center -= 2 * np.pi
            offset[step - start] = center - loc
    span, mean = np.ptp(offset), offset.mean()
    if span > 1:
        kind = "traveling"
    elif span > 0.1:
        kind = "oscillatory"
    elif mean < 0:
        kind = "delayed"
    else:
        kind = "anticipative"
    return (
        {
            "alpha": alpha,
            "m": m,
            "speed_rad_ms": speed,
            "state": kind,
            "offset_mean_rad": mean,
            "span_rad": span,
        },
        t,
        offset,
    )


def fig10(store):
    results = []
    for alpha in (0.006, 0.012, 0.02):
        for m in (0.0, 0.025, 0.1, 0.15, 0.2, 0.25, 0.3):
            metric, t, offset = weak_point(alpha, m)
            results.append(metric)
            store[f"a{alpha}_m{m}"] = offset[::20]
    store["t"] = t[::20]
    for m in (0.0, 0.1):
        for speed in (0.001, 0.0015, 0.002):
            metric, _, _ = weak_point(0.02, m, speed)
            results.append(metric)
    return results


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(description="Check the lag dependence on tau at m=0.")
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "build/reproduction/supplements",
    )
    folder = p.parse_args().out
    folder.mkdir(parents=True, exist_ok=True)
    values = []
    for tau in (1.5, 3.0, 6.0):
        metric, _, _ = weak_point(0.02, 0.0, tau=tau)
        values.append(dict(tau_ms=tau, **metric))
    (folder / "fig10-tau.json").write_text(json.dumps(values, indent=2) + "\n")
