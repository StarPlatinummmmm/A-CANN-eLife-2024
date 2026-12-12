"""Build interactive study media from Fig. 3c–e and Wang's original panels."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import find_peaks

from elife_linear import integrate


def build(run, sources, out, backend="canns"):
    saved = np.loadtxt(run / "elife-fig3cde.csv", delimiter=",", skiprows=1)
    input_pos = saved[:, 2]
    crossings = np.flatnonzero((input_pos[:-1] < 0) & (input_pos[1:] >= 0))
    if len(crossings) != 1:
        raise ValueError("Expected one forward input crossing through zero in the retained lap")
    k = crossings.item()
    t_native = saved[:, 0]*1000
    t_cross = np.interp(0., input_pos[k:k+2], t_native[k:k+2])
    t = np.arange(-1000., 1001., 2.)
    targets = t_cross + t
    after = np.searchsorted(t_native, targets)
    assert after[0] > 0 and after[-1] < len(t_native)
    lo, hi = after[0]-1, after[-1]
    # Include both ends of the periodic track. Site 512 is site 0.
    cells = np.arange(0, 513, 4)
    zero_column = cells.tolist().index(256)
    activity = []
    zero_rate = []

    def sample(i, rates):
        if lo <= i <= hi:
            activity.append(rates[cells % 512].copy())
            zero_rate.append(float(rates[256]))

    ms, traces = integrate(145, 1, sample_activity=sample, backend=backend)
    np.testing.assert_allclose(traces.T, saved[:, 2:], rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(ms / 1000, saved[:, 0], atol=1e-10)
    native_pop = np.asarray(activity)
    assert native_pop.shape == (hi-lo+1, len(cells))
    # Native time step is 0.3 ms. Interpolate both plots onto the same exact 2 ms clock.
    pop = np.stack([np.interp(targets, t_native[lo:hi+1], col) for col in native_pop.T], axis=1)
    zero_rate = np.interp(targets, t_native[lo:hi+1], zero_rate)
    np.testing.assert_allclose(pop[:, zero_column], zero_rate, rtol=0, atol=1e-15)
    input_frames = np.interp(targets, t_native, traces[0])
    np.testing.assert_allclose(input_frames[t == 0], 0., atol=1e-10)
    # Detect peaks in the same 2 ms samples that the viewer actually draws for cell 256.
    maxima = find_peaks(zero_rate)[0]
    reference_ms = ms[find_peaks(traces[1] - traces[0], prominence=.1)[0]]
    period = np.diff(reference_ms).mean()
    velocity = np.gradient(np.unwrap(traces[1]), ms)
    events = []
    for j in maxima:
        when = targets[j]
        reference = reference_ms[np.argmin(np.abs(reference_ms-when))]
        angle = 90 + 360*(when-reference)/period
        forward = np.interp(when, ms, velocity) > 0
        events.append([int(j), round(angle, 3), bool(forward)])
    data = dict(t=t.tolist(),
                input=input_frames.round(6).tolist(), center=np.interp(targets, t_native, traces[1]).round(6).tolist(),
                zeroColumn=zero_column, zeroRate=zero_rate.tolist(), rateScale=float(pop.max()),
                pos=(-np.pi+cells*2*np.pi/512).round(5).tolist(),
                activity=np.rint(pop/pop.max()*255).astype(int).tolist(), events=events)
    out.mkdir(parents=True, exist_ok=True)
    (out / "linear-trace-peak-times.js").write_text("window.linearTrace=" + json.dumps(data, separators=(",", ":")) + ";\n")
    if sources is None:
        return
    # Wang & Pfeiffer, Science 2020. Full submitted figures from the PMC manuscript.
    for filename, expected, crop in [
        ("wang-fig3", (1920,1043), (0, 0, 970, 612)),   # A, all four example cells
        ("wang-fig1", (1920,1233), (0, 251, 940, 756)),  # B, arenas and linear tracks
    ]:
        with Image.open(sources / (filename + ".jpg")) as im:
            assert im.size == expected
            im.crop(crop).save(out / (filename + "-panel.png"))
    print(f"{len(t)} frames from -1000 to +1000 ms, {len(cells)} cells, {len(events)} rate peaks; original traces matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "sources", "out"):
        parser.add_argument(name, type=Path, nargs="?" if name == "sources" else None)
    parser.add_argument("--backend", choices=("canns", "numpy"), default="canns")
    args = parser.parse_args()
    build(args.run, args.sources, args.out, args.backend)
