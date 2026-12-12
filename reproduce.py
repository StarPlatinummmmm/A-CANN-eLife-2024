"""Build the eLife simulations, website, or regression checks from the repository root."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def phase(out, recompute):
    scripts = ROOT / "reproductions/phase_diagram"
    grid = ROOT / "reference/grid.csv.gz"
    if recompute:
        work = out / "grid-run"
        run(scripts / "grid_jobs.py", work, "--grid-only")
        solver = work / "ring_fft"
        subprocess.run([
            *shlex.split(os.environ.get("CC", "cc")), "-O3",
            *shlex.split(os.environ.get("CPPFLAGS", "")), scripts / "ring_fft.c",
            *shlex.split(os.environ.get("LDFLAGS", "")), "-lfftw3", "-lm", "-o", solver,
        ], check=True)

        def integrate(job):
            subprocess.run([solver, job], cwd=work, check=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(integrate, sorted((work / "jobs").glob("*.txt"))))
        run(scripts / "measure_grid.py", work, out / "measured")
        grid = out / "measured/grid.csv.gz"
    run(scripts / "figures.py", out, "--grid", grid)


def supplements(out):
    scripts = ROOT / "reproductions/supplements"
    for number in (7, 8, 9, 10):
        run(scripts / "simulate.py", number, "--out", out)
    run(scripts / "weak.py", "--out", out)
    run(scripts / "reference7.py", "--reference-csv",
        ROOT / "reference/fig7-reference.csv", "--out", out)
    run(scripts / "plot.py", "--out", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target", choices=("core", "linear", "cells", "maze", "phase", "fig6", "supplements", "web", "check")
    )
    parser.add_argument("--out", type=Path, help="Output directory for generated files")
    parser.add_argument("--backend", choices=("canns", "numpy"), help="select a solver for core, linear, cells, maze or web (default: canns)")
    parser.add_argument("--inputs", type=Path, help="Optional source files for the experimental panels")
    parser.add_argument("--recompute", action="store_true",
                        help="phase only: integrate all 10,101 conditions with FFTW before plotting")
    args = parser.parse_args()
    if args.recompute and args.target != "phase":
        parser.error("--recompute applies only to phase")
    fixed_backends = {"phase": None, "fig6": "canns", "supplements": "numpy"}
    if args.backend and args.target in fixed_backends and args.backend != fixed_backends[args.target]:
        parser.error(f"{args.target} uses its figure-specific solver; omit --backend")
    backend = args.backend or "canns"
    out = (args.out or Path("build/web" if args.target == "web" else "build/reproduction")).resolve()
    if args.target == "phase":
        phase(out / "phase", args.recompute)
    elif args.target == "fig6":
        run("reproductions/fig6/reproduce_fig6.py", "--out", out / "fig6")
    elif args.target == "supplements":
        supplements(out / "supplements")
    elif args.target == "check":
        run("-m", "unittest", "discover", "-s", "tests", "-v")
    elif args.target == "web":
        run(
            "scripts/build_web.py",
            *([args.inputs.resolve()] if args.inputs else []),
            out,
            "--backend",
            backend,
        )
        run("scripts/check_web.py", out / "site", "--portable")
    else:
        for target, script, flag in (
            ("linear", "tracking/elife_linear.py", "--out"),
            ("cells", "tracking/bimodal.py", "--output"),
            ("maze", "tmaze/alternation.py", "--out"),
        ):
            if args.target in (target, "core"):
                run(
                    Path("reproductions") / script,
                    flag,
                    out / target,
                    "--backend",
                    backend,
                )


if __name__ == "__main__":
    main()
