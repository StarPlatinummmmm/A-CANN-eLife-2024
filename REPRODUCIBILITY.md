# Reproduce the core results

Run the commands from the repository root using Python 3.12. The [result-to-code map](COVERAGE.md) identifies the model and analysis behind each interactive figure.

## Set up Python

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

The lock file records the versions used for the reference figures. For development, [requirements.txt](requirements.txt) gives the minimum versions. The reference plots use DejaVu Sans.

## Run the simulations

These three commands use the included model code and require no experimental files. Choose new output directories for each run.

```sh
python reproductions/tracking/elife_linear.py --source-dir author --out build/linear
python reproductions/tracking/bimodal.py --script author/fig4/fig4gh.py --output build/cells
python reproductions/tmaze/alternation.py --out build/maze
```

- **Linear track.** Open `build/linear/elife-fig2f.png` for population tracking and `elife-fig3cde.png` in the same directory for single-cell phase coding. The corresponding CSV files contain the numerical traces.
- **Unimodal and bimodal cells.** The original Figure 4g–h analysis writes figures and `panel-data.npz` to `build/cells/`.
- **T-maze.** Open `build/maze/alternation.png` to inspect decoded lateral position and the firing rates of the two arm probes. The sweep order is recorded in `branches.csv`.

## Build the interactive study

Obtain the [Kay et al. (*Cell*, 2020) PDF](https://doi.org/10.1016/j.cell.2020.01.014) and place it at `inputs/kay-cell.pdf`. The preparation script checks the PDF and fetches the eLife article and the two Wang figure images used in the experimental comparisons. For an offline build, supply all four files using the names and checksums in [build_web.py](scripts/build_web.py).

```sh
python scripts/prepare_inputs.py inputs
python scripts/build_web.py inputs build/elife
python scripts/check_web.py build/elife/site
```

Use a fresh `build/elife` directory. The finished study opens at `studies/elife/index.html` under the generated `build/elife/site/` directory. To browse it over HTTP, serve that directory with a static web server. Numerical outputs are in `build/elife/products/`.

The tracking view displays published Figure 2g and recomputes three trajectories at fixed adaptation strength (*m* = 1.35). The remaining views link population sweeps to single-cell firing, compare model and recorded theta sequences, and animate firing rate and adaptation in the T-maze. The check command verifies 17 generated assets against the [reference hashes](reference/web-sha256.json).
