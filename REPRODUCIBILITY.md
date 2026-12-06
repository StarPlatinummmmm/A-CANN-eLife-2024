# Reproducing the eLife figures, movies, and website

The [figure guide](COVERAGE.md) maps each published item to its source and records how it was checked. Commands below assume a Linux compute server and a shell opened at the repository root.

## Build the website on a compute server

We built the reference outputs with Python 3.12, DejaVu Sans, and the six package versions in [requirements-lock.txt](requirements-lock.txt). Use that file to repeat the numerical and image checks. For development, [requirements.txt](requirements.txt) lists the dependency lower bounds.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
mkdir -p inputs
```

Obtain the [Kay et al. (*Cell*, 2020) PDF](https://doi.org/10.1016/j.cell.2020.01.014) through your own article access and save it as `inputs/kay-cell.pdf`. The preparation script checks this file and downloads the eLife Version of Record PDF and the two Wang figure JPEGs. On an offline host, provide all four files in `inputs/` before running the same commands. Their filenames and SHA-256 values are listed in [build_web.py](scripts/build_web.py). These checks matter because the panel crops depend on the page layout of the source edition.

```sh
python scripts/prepare_inputs.py inputs
python scripts/build_web.py inputs build/elife
python scripts/check_web.py build/elife/site
python -m http.server 8000 --directory build/elife/site
```

Choose a fresh build directory. Open [the eLife study](http://localhost:8000/studies/elife/) in a browser connected to the server’s port 8000. The build regenerates both weight matrices, the circuit and adaptation illustrations, published panel crops, three sets of tracking frames, linear-track firing-rate and phase traces, two synchronized T-maze sprite sheets, MP4 exports, and three simulation–experiment comparisons. Numerical intermediates are written to `build/elife/products/`. The tracking and decoding routines live under [reproductions/tracking](reproductions/tracking/) and [reproductions/tmaze](reproductions/tmaze/), with browser playback in [web/studies/elife](web/studies/elife/).

To export the two looping README animations from the completed website build, run `python scripts/readme_demos.py build/elife/site/atlas/joint-study assets`. Both use two successive theta cycles from the simulated firing-rate fields. The linear-track view follows the moving input, and the T-maze view uses a fixed spatial frame and color scale.

## Reproduce published model analyses

```sh
python scripts/paper_panels.py /path/to/octave-prefix build/paper
python reproductions/tracking/bimodal.py --script author/fig4/fig4gh.py --output build/paper/fig4gh
python scripts/model_movies.py build/elife build/model-movies
python scripts/reference_media.py build/publication-reference
```

The Octave installation must include `bin/octave-cli` and a working gnuplot installation with the pngcairo terminal. The panel adapter saves each figure alongside its numerical arrays and records the original script hash and the edits needed for Octave compatibility. The movie command uses the website build above to render four model movies. The final command downloads the publisher’s six main figures, ten appendix figures and four videos, then verifies their SHA-256 hashes. These downloads, the model movies, and the simulation outputs each have their own directory.

For the full frequency sweep on the released parameter grid, run [fig2ghi.m](author/fig2ghi.m) in MATLAB from a writable copy of [author](author/). To use the axes of the published panel, add the repository to your MATLAB path and run [paper_phase_grid.m](scripts/paper_phase_grid.m) from a fresh output directory on the server. Each of the 111 × 91 conditions integrates [omega_simulate.m](author/omega_simulate.m) for 27 s of model time. Point-by-point validation of the entire Version of Record grid remains open. The website displays the published Figure 2g and animates three independently simulated conditions.

## Numerical checks

In a clean server build at fixed *m* = 1.35, the decoded offset spanned 10.7478 rad under weak input, 0.7298 rad under intermediate input, and less than 0.0001 rad under strong input. At the 2 ms display resolution, the place-field probe had 28 firing-rate peaks over two seconds. The four-cycle T-maze excerpt comprised 124 posterior frames, each with 318 position bins.

[check_web.py](scripts/check_web.py) compares 17 files with the [reference hashes](reference/web-sha256.json), including simulation frame arrays, both maze sprite sheets and all three comparison plates. The static linear-track fallback uses the same numerical readout, although Matplotlib versions can change its rendering. SVG internal IDs, PDF renderers and MP4 encoders can also affect file bytes.

The independent experimental panels come from [Wang, Foster & Pfeiffer (*Science*, 2020)](https://doi.org/10.1126/science.abb4151) and [Kay et al. (*Cell*, 2020)](https://doi.org/10.1016/j.cell.2020.01.014). The comparison scripts select and crop these published panels and align them with the simulations. They start from the published figures rather than raw experimental spike trains.

## Source provenance

The [author directory](author/) contains the MATLAB and Python files and [Code_instruction.pdf](author/Code_instruction.pdf) from [eLife Source Code 1](https://cdn.elifesciences.org/articles/87055/elife-87055-code1-v1.zip), SHA-256 `b940beca4d99f4099a08ae42492db3d5d3e0ec99359490ee1d6b54ddb9729cc5`. The source files preserve their original line endings. The publisher’s supplementary package also includes bitmap examples. Reference hashes for the outputs of nine MATLAB entry points are recorded in [octave-panels.json](reference/octave-panels.json). The paper, supplementary files and independent experimental recordings retain their respective authorship and terms.
