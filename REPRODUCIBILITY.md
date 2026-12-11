# Reproduce the core results

Run the commands from the repository root using Python 3.12. The [result-to-code map](COVERAGE.md) identifies the model and analysis behind each interactive figure.

## Set up Python

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

The lock file records the versions used for the reference figures. For development, [requirements.txt](requirements.txt) gives the minimum versions. The reference plots use DejaVu Sans.

## Run the simulations

These three commands use the included model code and require no experimental files. Choose new output directories for each run.

```sh
python reproductions/tracking/elife_linear.py --out build/linear
python reproductions/tracking/bimodal.py --script author/fig4/fig4gh.py --output build/cells
python reproductions/tmaze/alternation.py --out build/maze
```

- **Linear track.** Open `build/linear/elife-fig2f.png` for population tracking and `elife-fig3cde.png` in the same directory for single-cell phase coding. The corresponding CSV files contain the numerical traces. In `elife-fig3e-peaks.csv`, each firing peak is recorded at its measured cycle with both raw and wrapped theta phase. Figure 3e plots the wrapped phase and repeats it one turn higher.
- **Unimodal and bimodal cells.** The original Figure 4g–h analysis writes figures and `panel-data.npz` to `build/cells/`.
- **T-maze.** Open `build/maze/alternation.png` to inspect decoded lateral position and the firing rates of the two arm probes. The sweep order is recorded in `branches.csv`.

The default backend uses double precision and the official [CANNs 1.5.0](https://pypi.org/project/canns/1.5.0/) SFA update. The [model adapters](reproductions/core/elife_canns.py) implement the published endpoint-free periodic grid, convolution kernel, and rectification order. Figure 2g integrates adaptation from the pre-step drive. Figure 5 restricts activity to the accessible maze and integrates adaptation after rectification. Add `--backend numpy` to any simulation command for the reference integrator. The T-maze uses the same NumPy random stream on both backends (seed 87055).

## Spatial tasks and visualization

The default linear-track protocols advance a `canns_lib.spatial.Agent` at fixed speed in a periodic environment of circumference 2π. Figures 2 and 3 first sample the cue after one step. The Figure 4 protocol first samples the initial position. In the T-maze, two solid polygons specify the slightly different junction corners of the input and neural-activity masks. The agent follows the central arm, and the sensory input carries the published lateral offset. The independent NumPy solver retains the analytic trajectories and raster masks for numerical comparisons.

The demonstration renderers use native agent trajectory plots for the animal or position cue. The neural firing-rate profiles, adaptation fields and spike phases are model readouts with separate axes and color scales. [canns-lib spatial API](https://pypi.org/project/canns-lib/0.12.0/)

Run `python -m unittest discover -s tests -v` for the periodic seam, all 60,318 Figure 4 cue positions, and both T-maze mask boundaries and the full stem traversal.

## Build the interactive study

Obtain the [Kay et al. (*Cell*, 2020) PDF](https://doi.org/10.1016/j.cell.2020.01.014) and place it at `inputs/kay-cell.pdf`. The preparation script checks the PDF and fetches the eLife article and the two Wang figure images used in the experimental comparisons. For an offline build, supply all four files using the names and checksums in [build_web.py](scripts/build_web.py).

```sh
python scripts/prepare_inputs.py inputs
python scripts/build_web.py inputs build/elife
python scripts/check_web.py build/elife/site
python scripts/readme_demos.py build/elife/site/atlas/joint-study assets
python scripts/model_movies.py build/elife build/model-movies
```

Use a fresh `build/elife` directory. The finished study opens at `studies/elife/index.html` under the generated `build/elife/site/` directory. To browse it over HTTP, serve that directory with a static web server. Numerical outputs are in `build/elife/products/`.

For a matched comparison, run both builds on the same host using the same inputs. The comparison checks the full retained tracks, probe peaks and phases, all maze frames and arm transitions, sampled spikes, and the time series displayed by the interactive figures.

```sh
python scripts/build_web.py inputs build/numpy --backend numpy
python scripts/compare_backends.py build/numpy build/elife
```

The tracking view displays published Figure 2g and recomputes three trajectories at fixed adaptation strength (*m* = 1.35). The remaining views link population sweeps to single-cell firing, compare model and recorded theta sequences, and animate firing rate and adaptation in the T-maze. The check command verifies 17 generated assets against the [reference hashes](reference/web-sha256.json).

## Matched server run

Both backends used the same inputs and random seeds on the same Linux CPU host. Across 13,709 retained samples per tracking condition, the largest difference in exported decoded position was approximately 1 × 10⁻¹¹ rad. All 43 probe peaks had identical sample indices and exported phases. The maze produced 18 alternating arm sweeps with identical peak times (median interval 91.8 ms). The four example cells had identical sampled spike counts and phases. The largest difference in the corresponding fractional Poisson expectations was 0.00134 spikes per phase bin. The [release](https://github.com/StarPlatinummmmm/A-CANN-eLife-2024/releases/tag/canns-backend-1) includes the field-by-field comparison.

After migrating the spatial tasks to canns-lib 0.12.0, we repeated the comparison on Linux and also compared against the pre-migration CANNs build. The decoded trajectories agreed within 1.1 × 10⁻¹¹ rad, all 43 exported peak phases matched, and all 18 T-maze arm identities and peak times matched. The four sampled spike trains also matched on that host. In a separate macOS run, unimodal example cell 342 had 5,993 spikes with CANNs and 5,992 with NumPy, both before and after the migration. For exact spike comparisons, use the same host and pinned environment.

To check the periodic wrap, the published Figure 4 sampling convention, and both T-maze boundaries independently of rendering, run `python -m unittest discover -s tests -v`.
