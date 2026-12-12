"""Export a fixed-m slice of the released omega_simulate.m ring model.

The eLife 87055 supplement and the earlier tracking supplement ship identical
omega_simulate.m files. The published-panel viewer calls simulate() directly from elife_slice_assets.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from linear_task import RingTracking1D, TrajectoryOnlyModel

M = 1.35
ALPHAS = (.074, .115, .154)  # Interactive Fig. 2g slice at fixed adaptation.
WIDTH_RAD = .4
# omega_simulate.m time grid and Fig. 2g excerpt, in milliseconds.
SIMULATION_MS = 27000
WARMUP_MS = 4500
MOVIE_START_MS = 5400
MOVIE_DURATION_MS = 600
FRAME_INTERVAL_MS = 3
DT = .3
SPEED = 4.36 / 3 * 1e-3
BLOCK_STEPS = 4096  # Drive blocks for the jitted pass, which bounds the retained history.


def extended_map(alpha, m, state, folder):
    columns = []
    weak = np.linspace(.09, alpha[0], 21)
    for index, value in enumerate(weak):
        with np.load(folder / f"column-{index:02d}.npz") as result:
            np.testing.assert_allclose(value, result["alpha"], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(result["m"], m)
            columns.append(result["state"])
    np.testing.assert_array_equal(columns[-1], state[0])
    alpha = np.concatenate((weak[:-1], alpha))
    state = np.vstack((columns[:-1], state))
    return alpha, state, map_geometry(alpha, m, state)


def map_geometry(alpha, m, state):
    import contourpy

    assert state.shape == (len(alpha), len(m)) and np.isin(state, [1, 2, 3, 4]).all()
    # Smooth tracking includes the delayed and anticipative subtypes.
    contours = contourpy.contour_generator(
        x=alpha, y=m, z=np.maximum(state.T, 2), fill_type="OuterOffset", line_type="Separate")
    regions = []
    for level in (2, 3, 4):
        points, offsets = contours.filled(level-.5, level+.5)
        polygons = []
        for vertices, cuts in zip(points, offsets):
            polygons.append([vertices[lo:hi].round(6).tolist() for lo, hi in zip(cuts, cuts[1:])])
        regions.append(polygons)
    edges = [line.round(6).tolist() for level in (2.5, 3.5) for line in contours.lines(level)]
    return {"regions": regions, "edges": edges}


def export(grid_path, out, extension=None):
    if grid_path.is_dir():
        alpha, m = np.linspace(.125, .4, 56), np.linspace(1, 5, 161)
        columns = []
        for index, value in enumerate(alpha):
            with np.load(grid_path / f"column-{index:02d}.npz") as col:
                np.testing.assert_allclose(col["alpha"], value, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(col["m"], m)
                columns.append(col["state"])
        state = np.stack(columns)
    else:
        with np.load(grid_path) as grid:
            alpha, m, state = grid["alpha"], grid["m"], grid["state"]
    if extension is None:
        geometry = map_geometry(alpha, m, state)
    else:
        alpha, state, geometry = extended_map(alpha, m, state, extension)
    print("Grid:", state.shape, "alpha:", alpha[[0, -1]], "m:", m[[0, -1]])
    data = simulate(M, ALPHAS)
    data.update(geometry, mr=[float(m[0]),float(m[-1])], ar=[float(alpha[0]),float(alpha[-1])])
    write_frames(data, out)


def seam_offset(centers, loc):
    """Decoded displacement, unwrapped across the periodic display seam."""
    decoded = np.where((loc > np.pi - .8) & (centers < -np.pi + .8), centers + 2 * np.pi, centers)
    decoded = np.where((decoded > np.pi - .8) & (loc < -np.pi + .8), decoded - 2 * np.pi, decoded)
    return decoded - loc


def simulate(adaptation=M, alphas=ALPHAS, backend="canns"):
    if not len(alphas):
        raise ValueError("Select at least one input strength")
    n = 512
    x = np.linspace(-np.pi, np.pi, n, endpoint=False)
    phase = np.exp(1j*x)
    kernel_dist = np.minimum(x-x[0], np.pi-x)
    kernel = np.exp(-kernel_dist**2/(2*WIDTH_RAD**2))/(5*np.sqrt(2*np.pi)*WIDTH_RAD)
    if backend == "canns":
        from elife_canns import TrackingRing
        rings = [TrackingRing(kernel, 5., adaptation, 3., 144., DT, 5., width=WIDTH_RAD, simultaneous=True)
                 for _ in alphas]
    elif backend == "numpy":
        weights = np.fft.rfft(kernel)
    else:
        raise ValueError(f"Unknown backend: {backend}")
    u, v, rate = np.zeros((3, len(alphas), n))
    positions = RingTracking1D(TrajectoryOnlyModel(), -5*np.pi/8, SPEED, DT,
                               round(SIMULATION_MS / DT) + 1).positions
    # Keep the fixed model origin for both input and neural coordinates.
    first = round(MOVIE_START_MS / DT)
    stride = round(FRAME_INTERVAL_MS / DT)
    count = round(MOVIE_DURATION_MS / FRAME_INTERVAL_MS) + 1
    probe_x = np.linspace(-np.pi, np.pi, 160)
    warmup = round(WARMUP_MS / DT)
    frame_steps = first + stride * np.arange(count)
    frame_steps = frame_steps[frame_steps < len(positions)]
    offset = []
    frames = []
    if backend == "canns":
        # One jitted pass per model and block; the drive stays in numpy so the
        # stimulus is the released one and the scan only integrates the rings.
        import brainpy.math as bm
        for start in range(0, len(positions), BLOCK_STEPS):
            stop = min(start + BLOCK_STEPS, len(positions))
            loc = positions[start:stop]
            dist = np.abs(x - loc[:, None])
            base = np.exp(-np.minimum(dist, 2*np.pi-dist)**2/(4*WIDTH_RAD**2))
            centers = np.empty((stop - start, len(alphas)))
            profiles = []
            for i, model in enumerate(rings):
                profile, rates = bm.for_loop(lambda j, drive: model.advance(drive)[:2],
                                             (bm.arange(stop - start), alphas[i] * base))
                profiles.append(np.asarray(profile))
                centers[:, i] = np.angle(np.sum(phase * np.asarray(rates), axis=1))
            # The retained window starts one step before the released warmup ends.
            if stop > warmup - 1:
                kept = slice(max(0, warmup - 1 - start), None)
                offset.append(seam_offset(centers[kept], loc[kept][:, None]))
            for step in frame_steps[(frame_steps >= start) & (frame_steps < stop)]:
                frames.append([np.interp(probe_x, x, profiles[i][step - start], period=2*np.pi)
                               for i in range(len(alphas))])
        offset = np.concatenate(offset)
        input_frames = positions[frame_steps]
    else:
        input_frames = []
        for step in range(len(positions)):
            loc = positions[step]
            dist = np.abs(x-loc)
            drive = np.asarray(alphas)[:, None]*np.exp(-np.minimum(dist, 2*np.pi-dist)**2/(4*WIDTH_RAD**2))
            dv = DT*(-v+adaptation*u)/144
            u += DT*(-u+np.fft.irfft(weights*np.fft.rfft(rate), n=n)-v+drive)/3
            np.maximum(u, 0, out=u)
            v += dv
            sq = u*u
            rate = 5*sq/(1+5*sq.sum(axis=1,keepdims=True))
            centers = np.angle(np.sum(phase*rate, axis=1))
            if step + 1 >= warmup:
                offset.append(seam_offset(centers, loc))
            if first <= step <= first+(count-1)*stride and (step-first)%stride == 0:
                input_frames.append(loc)
                frames.append([np.interp(probe_x, x, row, period=2*np.pi) for row in u])
        offset = np.asarray(offset)
        input_frames = np.asarray(input_frames)
    spans = np.ptp(offset, axis=0)
    frames = np.array(frames).transpose(1,0,2)
    # Use the peak of the spatial profile shown above the trajectory. Exclude the
    # duplicated +pi endpoint so the periodic seam has a single representative.
    peak_index = np.argmax(frames[:, :, :-1], axis=2)
    encoded = np.rint(frames/frames.max()*255).astype(int)
    selected = np.take_along_axis(encoded, peak_index[:, :, None], axis=2)[:, :, 0]
    np.testing.assert_array_equal(selected, encoded.max(axis=2))
    np.testing.assert_allclose(np.diff(np.unwrap(input_frames)), SPEED*DT*stride, atol=1e-10)
    data = dict(m=adaptation, alpha=alphas, span=spans.round(4).tolist(), 
                input=np.round(input_frames, 6).tolist(), peakIndex=peak_index.tolist(),
                stepMs=DT*stride, speed=SPEED, x=[probe_x[0],probe_x[-1]], width=WIDTH_RAD,
                uMax=float(frames.max()), u=encoded.tolist())
    return data


def write_frames(data, out):
    out.write_text('window.alphaSlice='+json.dumps(data,separators=(',',':'))+';\n')
    print("m", data["m"], "alpha", data["alpha"], "offset spans", data["span"])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--extension', type=Path, help='Directory of verified weak-input columns')
    args=parser.parse_args()
    export(args.grid,args.out,args.extension)
