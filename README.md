# Firing rate adaptation affords place cell theta sweeps, phase precession, and procession

[![eLife 2024](https://img.shields.io/badge/eLife-2024-blue)](https://doi.org/10.7554/eLife.87055.4)
[![Interactive Website](https://img.shields.io/badge/Interactive-Website-167669)](http://127.0.0.1:18765/studies/elife/)
[![Code License MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

**Tianhao Chu<sup>1†</sup>, Zilong Ji<sup>1,2†</sup>, Junfeng Zuo<sup>1</sup>, Yuanyuan Mi<sup>3</sup>, Wen-hao Zhang<sup>4</sup>, Tiejun Huang<sup>5</sup>, Daniel Bush<sup>6</sup>, Neil Burgess<sup>2</sup>, and Si Wu<sup>1*</sup>**

<sup>1</sup> Peking University · <sup>2</sup> University College London · <sup>3</sup> Tsinghua University · <sup>4</sup> UT Southwestern Medical Center · <sup>5</sup> School of Computer Science, Peking University · <sup>6</sup> Department of Neuroscience, Physiology and Pharmacology, UCL<br>
<sub>† Equal contribution · * Corresponding author (`siwu@pku.edu.cn`)</sub>

---

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo-linear-sweeps.gif" alt="1D oscillatory tracking and theta sweeps" width="100%" />
      <br />
      <sub><b>Linear track:</b> Forward–backward oscillatory tracking and theta sweeps</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo-tmaze-sweeps.gif" alt="2D T-maze alternating theta sweeps" width="100%" />
      <br />
      <sub><b>T-maze:</b> Adaptation-driven left–right alternating sweeps</sub>
    </td>
  </tr>
</table>

The **Interactive Website** badge opens the eLife study through the local A-CANN Hub preview connection. To run the study on another computer, follow the [website build instructions](REPRODUCIBILITY.md#build-the-website-on-a-compute-server).

## Overview

This repository accompanies our *eLife* (2024) paper, **[Firing rate adaptation affords place cell theta sweeps, phase precession, and procession](https://doi.org/10.7554/eLife.87055.4)**, and is part of the **A-CANN Hub** series on adaptive attractor dynamics of cognitive maps.

We show that introducing a single local biophysical mechanism—**spike-frequency adaptation (SFA)**—into a continuous attractor neural network (CANN) unifies a broad set of online hippocampal dynamics without dedicated switching circuits:

- **Oscillatory tracking & 1D theta sweeps**: Competition between moving position input and intrinsic adaptation drives forward–backward sweeps around the animal's physical location.
- **Phase precession & procession**: Forward and reverse sweeps naturally produce opposing single-cell theta phase shifts, and tuning adaptation strength smoothly interpolates between bimodal and unimodal place cells.
- **T-maze sweep alternation**: Adaptation lingering in a recently swept arm pushes the next theta sweep into the opposite arm, generating constant left–right cycling of prospective trajectories.

## Repository Structure

```text
A-CANN-eLife-2024/
├── author/             # Original MATLAB & Python scripts released with eLife Source Code 1
├── reproductions/      # Clean Python re-implementations for tracking, phase coding, and T-maze sweeps
│   ├── tracking/       # 1D ring attractor, phase diagram slices, unimodal/bimodal spike analyses
│   └── tmaze/          # 2D T-maze alternation, posterior decoding, and animation generators
├── scripts/            # Entry points for reproducing paper panels, movies, and building the web study
├── web/                # Source files for the interactive study webpage
├── reference/          # Reference hashes and supplementary verification manifests
├── COVERAGE.md         # Figure-by-figure reproduction guide
└── REPRODUCIBILITY.md  # Full server build instructions, input provenance, and numerical checks
```

## Quick Start

Install the Python dependencies in a fresh virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Core model simulations and figure analyses live in `reproductions/tracking/` (1D oscillatory tracking, phase precession/procession, unimodal vs. bimodal firing) and `reproductions/tmaze/` (T-maze alternating sweeps and Bayesian decoding). For example, to run the bimodal spike analysis directly from the original Python driver:

```bash
python reproductions/tracking/bimodal.py --script author/fig4/fig4gh.py --output build/paper/fig4gh
```

Original MATLAB scripts from the published *eLife* archive are preserved under `author/` (see `author/Code_instruction.pdf` for usage).

## Reproducing Paper Figures & Interactive Website

- **Figure-by-figure map**: See [`COVERAGE.md`](COVERAGE.md) for the exact mapping between published figures/videos and executable scripts.
- **Full paper reproduction & web build**: Step-by-step commands for Octave/MATLAB batch runs, rendering model movies, rebuilding the interactive website, and verifying numerical hashes are documented in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Independent Experimental References

Simulation–experiment comparison plates in the interactive study reference published rodent recordings from:
- Wang, M., Foster, D. J., & Pfeiffer, B. E. (2020). Alternating sequences of future and past behavior encoded within hippocampal theta oscillations. *Science*, 370(6513), 247–250. [Article](https://doi.org/10.1126/science.abb4151)
- Kay, K., et al. (2020). Constant sub-second cycling between representations of possible futures in the hippocampus. *Cell*, 180(3), 552–567.e25. [Article](https://doi.org/10.1016/j.cell.2020.01.014)

## Citation

If you find this model or codebase useful in your research, please cite:

```bibtex
@article{chu2024firing,
  title={Firing rate adaptation affords place cell theta sweeps, phase precession, and procession},
  author={Chu, Tianhao and Ji, Zilong and Zuo, Junfeng and Mi, Yuanyuan and Zhang, Wen-hao and Huang, Tiejun and Bush, Daniel and Burgess, Neil and Wu, Si},
  journal={eLife},
  volume={12},
  pages={RP87055},
  year={2024},
  doi={10.7554/eLife.87055.4}
}
```

## License

The code contributed to this repository is released under the [MIT License](LICENSE). The original eLife source archive retains its accompanying terms. Published *eLife* figures are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Independent experimental panels retain the copyright and licensing terms of their respective publications.
