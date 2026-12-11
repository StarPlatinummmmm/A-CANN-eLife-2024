"""Rebuild the self-contained eLife study on the compute host."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

import imageio_ffmpeg
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "elife-87055.pdf": "53aa0ce7cbac0952d0e898e319a433081d79e321b6153bd301155231cc7adc3e",
    "kay-cell.pdf": "7fbfdce805fd5d57794227dcb884caf51e61b12fa48db3a1338625e62ecbe66d",
    "wang-fig1.jpg": "5577f513ebb5b72a54f775fbcf730029f79dae77a42f9c937668084e7aef217f",
    "wang-fig3.jpg": "1fd58d46604469264456e1902b33b2a51bbd6b3492e5a203a8caf6514937c4f6",
}

def run(study, script, *args):
    subprocess.run([sys.executable, ROOT / "reproductions" / study / (script + ".py"), *args], check=True)

def build(inputs, output, backend="canns"):
    for name, expected in INPUTS.items():
        path = inputs / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected source file: {path}")
    if output.exists():
        raise FileExistsError(f"Choose a new build directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        base = Path(temp)
        site = base / "site"
        shutil.copytree(ROOT / "web", site)
        atlas = site / "atlas" / "joint-study"
        atlas.mkdir(parents=True)
        provenance = {"backend": backend, "numpy": version("numpy"),
                      "canns-lib": version("canns-lib"), "maze_seed": 87055,
                      "spike_sampling_seed": 42}
        if backend == "canns":
            provenance.update(canns=version("canns"), brainpy=version("brainpy"), jax=version("jax"),
                              models=["CANN1D_SFA", "CANN2D_SFA"])
        (atlas / "simulation.json").write_text(json.dumps(provenance, indent=2) + "\n")
        figures = site / "figures"
        figures.mkdir()
        author = ROOT / "author"
        linear = base / "linear"
        run("tracking", "model_circuit", atlas)
        run("tracking", "connection_maps", atlas)
        run("tracking", "elife_slice_assets", inputs / "elife-87055.pdf", atlas, "--backend", backend)
        run("tracking", "elife_linear", "--out", linear, "--backend", backend)
        shutil.copy(linear / "elife-fig3cde.png", figures / "elife.png")
        run("tracking", "joint_study", linear, inputs, atlas, "--backend", backend)
        for name in ("wang-fig1.jpg", "wang-fig3.jpg"):
            shutil.copy(inputs / name, atlas / name)
        spikes = base / "sampled-spikes.npz"
        run("tracking", "phase_spike_counts", author / "fig4/fig4gh.py", spikes, "--backend", backend)
        run("tracking", "spike_comparison", spikes, atlas / "wang-fig3-panel.png", atlas / "compare-cell-spikes.png")
        run("tracking", "population_comparison", atlas / "wang-fig1-panel.png", atlas / "compare-track-linear.png", "--backend", backend)
        run("tmaze", "maze_movie", atlas, imageio_ffmpeg.get_ffmpeg_exe(), "--backend", backend)
        run("tmaze", "maze_comparison", atlas / "frames.npz", inputs / "kay-cell.pdf", atlas / "maze-cycles-posterior.png")
        with pymupdf.open(inputs / "kay-cell.pdf") as kay:
            kay[6].get_pixmap(matrix=pymupdf.Matrix(2.7, 2.7), clip=(92, 96, 379, 207),
                              alpha=False).save(site / "atlas/kay-cycling.png")
        # Keep numerical intermediates next to the standalone website.
        (base / "products").mkdir()
        shutil.move(linear, base / "products/linear")
        shutil.move(spikes, base / "products/spikes.npz")
        shutil.move(atlas / "frames.npz", base / "products/maze-frames.npz")
        published = base / "finished"
        published.mkdir()
        site.rename(published / "site")
        (base / "products").rename(published / "products")
        published.rename(output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("canns", "numpy"), default="canns")
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    build(args.inputs.resolve(), args.output.resolve(), args.backend)
