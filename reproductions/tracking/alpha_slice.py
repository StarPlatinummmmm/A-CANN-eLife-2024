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
from linear_task import tracking_positions

M = 2.85
ALPHAS = (.130, .235, .345)
DT = .3
SPEED = 4.36 / 3 * 1e-3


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
    expected = [4, 3, 2]
    for a, kind in zip(ALPHAS, expected):
        if alpha[0] <= a <= alpha[-1]:
            assert state[np.abs(alpha-a).argmin(), np.abs(m-M).argmin()] == kind
    print("Grid:", state.shape, "alpha:", alpha[[0, -1]], "m:", m[[0, -1]])
    data = simulate(M, ALPHAS)
    data.update(geometry, mr=[float(m[0]),float(m[-1])], ar=[float(alpha[0]),float(alpha[-1])])
    write_frames(data, out)


def simulate(adaptation, alphas, backend="canns"):
    n = 512
    x = np.linspace(-np.pi, np.pi, n, endpoint=False)
    phase = np.exp(1j*x)
    kernel_dist = np.minimum(x-x[0], np.pi-x)
    kernel = np.exp(-kernel_dist**2/(2*.4**2))/(5*np.sqrt(2*np.pi)*.4)
    if backend == "canns":
        from elife_canns import TrackingRing
        rings = [TrackingRing(kernel, 5., adaptation, 3., 144., DT, 5., simultaneous=True)
                 for _ in alphas]
    elif backend == "numpy":
        weights = np.fft.rfft(kernel)
    else:
        raise ValueError(f"Unknown backend: {backend}")
    u, v, rate = np.zeros((3, 3, n))
    offset = []
    frames = []
    input_frames = []
    positions = tracking_positions(-5*np.pi/8, SPEED, DT, backend)
    # Keep the fixed model origin for both input and neural coordinates.
    first, stride, count = 18000, 10, 201
    probe_x = np.linspace(-np.pi, np.pi, 160)
    for step in range(90001):
        loc = next(positions)
        dist = np.abs(x-loc)
        drive = np.asarray(alphas)[:, None]*np.exp(-np.minimum(dist, 2*np.pi-dist)**2/(4*.4**2))
        if backend == "canns":
            for i, model in enumerate(rings):
                profile, rates, _ = model.advance(drive[i])
                u[i], rate[i] = profile, rates
        else:
            dv = DT*(-v+adaptation*u)/144
            u += DT*(-u+np.fft.irfft(weights*np.fft.rfft(rate), n=n)-v+drive)/3
            np.maximum(u, 0, out=u)
            v += dv
            sq = u*u
            rate = 5*sq/(1+5*sq.sum(axis=1,keepdims=True))
        centers = np.angle(np.sum(phase*rate, axis=1))
        if step >= 14999:
            decoded = np.where((loc>np.pi-.8)&(centers< -np.pi+.8),centers+2*np.pi,centers)
            decoded = np.where((decoded>np.pi-.8)&(loc< -np.pi+.8),decoded-2*np.pi,decoded)
            offset.append(decoded-loc)
        if first <= step <= first+(count-1)*stride and (step-first)%stride == 0:
            input_frames.append(loc)
            frames.append([np.interp(probe_x, x, row, period=2*np.pi) for row in u])
    spans = np.ptp(offset, axis=0)
    assert spans[0]>1 and .1<spans[1]<=1 and spans[2]<=.1, spans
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
                stepMs=DT*stride, speed=SPEED, x=[probe_x[0],probe_x[-1]], width=.4,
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
