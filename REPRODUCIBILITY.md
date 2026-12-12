# Reproduction guide

Start with the [installation instructions](README.md). The [requirements](requirements.txt) specify supported packages. To use the tested versions, install `requirements-lock.txt` instead. Run the commands from the repository root.

## Model simulations

```sh
python reproduce.py check
python reproduce.py core
python reproduce.py phase
python reproduce.py fig6
python reproduce.py supplements
```

The core target runs the linear track, cell populations and T-maze. CANNs is the default backend for these simulations and the interactive study. Use `python reproduce.py core --backend numpy --out build/numpy` for the NumPy implementation. The CANNs T-maze backend drives the CANNs place-cell network on a navigation task, so its connectivity follows geodesic distances; the NumPy backend keeps the released periodic Euclidean sheet. Walkable-path connectivity sweeps faster than the released sheet, so the two backends agree on alternation rather than on the number of sweeps, and `scripts/compare_backends.py` checks the branch sequence instead of the rate fields. The cell simulation protects existing results from overwriting.

- **Phase diagram.** The default command plots the [grid](reference/grid.csv.gz). For a new integration, install a C compiler and double-precision FFTW with headers, then run `python reproduce.py phase --recompute --out build/grid`. Set `CPPFLAGS` and `LDFLAGS` if FFTW is outside the compiler search path. The solver runs up to four job blocks at a time.
- **Figure 6.** The [CANNs protocol](reproductions/fig6/reproduce_fig6.py) runs 11 speeds per cell type and six silencing durations. The output directory contains `E2-Fig6.pdf`, `E2-spectra.pdf`, `E2-silencing.pdf`, `E2-Appendix4-5.pdf` and measurements under `data/`.
- **Appendix 1.** The [NumPy simulations](reproductions/supplements/) save arrays and metrics alongside each plot. Figure 7 aligns newly computed activity to the digitized time and rate columns of the [published trace](reference/fig7-reference.csv).

## Interactive study

```sh
python reproduce.py web
python -m http.server 8000 --directory build/web/site
```

Open the server’s `/studies/elife/` path. The default build generates the model panels locally and links to the experimental sources. The bundled [network](reference/elife-fig2a.png) and [phase diagram](reference/elife-fig2g.png) are from [Chu, Ji et al., Fig. 2](https://elifesciences.org/articles/87055/figures#fig2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

To display the experimental panels alongside the simulations, place the [Kay et al. PDF](https://doi.org/10.1016/j.cell.2020.01.014) in `inputs/kay-cell.pdf`. The preparation script retrieves the eLife PDF and Wang et al. figures and checks all four source files.

```sh
python scripts/prepare_inputs.py inputs
python reproduce.py web --inputs inputs --out build/comparisons
```

The web command checks generated images and scripts. For an exact file comparison with the [reference checksums](reference/web-sha256.json), run `python scripts/check_web.py build/comparisons/site`. Rasterization and numerical libraries affect file hashes across platforms.
