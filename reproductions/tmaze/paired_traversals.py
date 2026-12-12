"""Seed-paired Fig. 5 traversals using the released geometry and NumPy FFT backend."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

import numpy as np
from alternation import ADAPTATION_STRENGTH, INPUT_NOISE_SD, N, simulate

CONDITIONS = {
    "negative": (-.02, ADAPTATION_STRENGTH),
    "midline": (0., ADAPTATION_STRENGTH),
    "positive": (.02, ADAPTATION_STRENGTH),
    "half": (-.02, ADAPTATION_STRENGTH / 2),
    "off": (-.02, 0.),
}
# MATLAB row N/2 lies one grid spacing below coordinate zero.
MASK_CENTER = -2*np.pi/N
GEOMETRY_CHECK = {
    "maskcenter": (MASK_CENTER, ADAPTATION_STRENGTH),
    "maskminus": (MASK_CENTER-.02, ADAPTATION_STRENGTH),
    "maskplus": (MASK_CENTER+.02, ADAPTATION_STRENGTH),
    "noiseless": (-.02, ADAPTATION_STRENGTH),
}


def traversal(job):
    out, seed, name = job
    bias, strength = (CONDITIONS | GEOMETRY_CHECK)[name]
    noise_sd = 0. if name == "noiseless" else INPUT_NOISE_SD
    population = []

    def observe(step, time, rate):
        population.append((rate.max(), rate.sum()))

    samples = simulate(seed, "numpy", cue_y=bias, noise_sd=noise_sd, adaptation_strength=strength, observe=observe)
    path = out / f"{name}-{seed}.npz"
    staging = path.with_suffix(".partial.npz")
    np.savez_compressed(staging, samples=samples.astype("float32"),
                        population=np.asarray(population, dtype="float32"),
                        seed=seed, bias=bias, m=strength, noise_sd=noise_sd)
    os.replace(staging, path)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--geometry-check", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.out, seed, name) for seed in range(87055, 87065) for name in CONDITIONS]
    if args.geometry_check:
        jobs = [(args.out, seed, name) for seed in range(87055,87058) for name in GEOMETRY_CHECK
                if name != "noiseless" or seed == 87055]
    with ProcessPoolExecutor(args.workers) as pool:
        for path in pool.map(traversal, jobs):
            print(path.name, flush=True)
