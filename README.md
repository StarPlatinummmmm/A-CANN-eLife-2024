# Firing rate adaptation affords place cell theta sweeps, phase precession, and procession

Tianhao Chu, Zilong Ji and colleagues · eLife 12, RP87055 · Version of Record, 2024. [Article](https://doi.org/10.7554/eLife.87055.4) · [Published figures and videos](https://elifesciences.org/articles/87055/figures) · [Journal code archive](https://cdn.elifesciences.org/articles/87055/elife-87055-code1-v1.zip)

This repository contains the released MATLAB/Python source, model integrations and renderers for the interactive study. [Coverage by figure](COVERAGE.md) identifies the published panels with executable source, panels available as published artwork, and supplementary analyses whose original generators are missing.

## Build the website on a compute server

Use Python 3.12 on Linux. The PNG reference checks were recorded with DejaVu Sans and the package versions in requirements.txt. A fresh output directory is required. The input downloader checks each PDF or JPEG against the edition used to set panel crop coordinates.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_inputs.py inputs
python scripts/build_web.py inputs build/elife
python scripts/check_web.py build/elife/site
python -m http.server 8000 --directory build/elife/site
~~~

Open http://localhost:8000/studies/elife/. The four inputs are the eLife Version of Record PDF, the Kay *Cell* PDF and Wang’s Figures 1 and 3. On a compute host without Internet, copy the verified inputs into the same folder. The review bundle contains the eLife PDF and both Wang JPEGs. Kay’s PDF is available from the [Gillespie lab](https://www.gillespie-lab.com/pdfs/kay.pdf).

The build regenerates two weight matrices, the circuit and adaptation illustrations, cropped published panels, three sets of tracking frames, linear-track rate and phase traces, two synchronized maze sprite sheets, MP4 exports, and three simulation–experiment plates. Numerical intermediates are under build/elife/products/. The plotting and decoding definitions are in reproductions/tracking/ and reproductions/tmaze/. The browser playback code lives under web/studies/elife/.

## Reproduce published model analyses

~~~sh
python scripts/paper_panels.py /path/to/octave-prefix build/paper
python reproductions/tracking/bimodal.py --script author/fig4/fig4gh.py --output build/paper/fig4gh
python scripts/model_movies.py build/elife build/model-movies
python scripts/reference_media.py build/publication-reference
~~~

The Octave prefix must contain bin/octave-cli and a working gnuplot/pngcairo installation. The adapter writes every figure alongside the exported numerical arrays. It records the original script hash and compatibility edits. The final command obtains the published versions of all 6 main figures, 10 appendix figures and 4 videos and verifies their SHA-256 hashes. Simulation output, the four newly rendered model movies and the publisher’s reference media have separate directories.

For the expensive frequency sweep, run author/fig2ghi.m in MATLAB in a writable copy of author/. It uses the parameter grid in the distributed script. For the published axes, run scripts/paper_phase_grid.m from a fresh server output directory with the repository on the MATLAB path. Its 111 × 91 conditions each integrate the released omega_simulate.m for 27 s of model time. The full Version of Record grid has not been validated point-by-point. The interactive website uses the actual published Figure 2g with three freshly simulated conditions.

## Numerical checks

The standalone website was rebuilt in an empty server output directory. At fixed m = 1.35 the weak, intermediate and strong input conditions have decoded offset spans of 10.7478, 0.7298 and less than 0.0001 rad. Across the two-second place-field passage the probe has 28 firing-rate peaks at the 2 ms display resolution. The four-cycle T-maze excerpt contains 124 posterior frames over 318 position bins. The check_web script compares 17 files against the prior reviewed site, including the model frame arrays, both maze sprite sheets and all three comparison plates. The static linear-track fallback has the original numerical readout with version-dependent Matplotlib rendering. SVG internal IDs, PDF renderers and MP4 encoders can also change file bytes.

Wang, Foster & Pfeiffer [Science 2020](https://doi.org/10.1126/science.abb4151) and Kay et al. [Cell 2020](https://doi.org/10.1016/j.cell.2020.01.014) are the independent sources of the experimental panels. The code reproduces their selection, cropping and alignment with the simulations. The recorded spike trains and the original experimental decoding pipelines are upstream of those panels.

## Source provenance

author/ contains the .m and .py files and Code_instruction.pdf from Source code 1, SHA-256 b940beca4d99f4099a08ae42492db3d5d3e0ec99359490ee1d6b54ddb9729cc5. Source files retain their original line endings. The supplementary package also distributes bitmap examples. Reference hashes of the outputs of nine MATLAB entry points are retained in reference/octave-panels.json. The paper, supplementary files and the independent recordings retain their respective authorship and terms.
