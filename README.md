# Firing rate adaptation affords place cell theta sweeps, phase precession, and procession

[![eLife 2024](https://img.shields.io/badge/eLife-2024-blue)](https://doi.org/10.7554/eLife.87055.4)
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

## Overview

In this qualitative reproduction of our [eLife study](https://doi.org/10.7554/eLife.87055.4), a moving position input draws a localized bump of activity along a track. Firing-rate adaptation suppresses recently active cells, driving the bump past the animal and back again. The two passes through a place field produce theta phase precession and procession. Near a T-maze junction, residual adaptation in one arm favors the other on the next cycle.

[Figures and analyses](COVERAGE.md) · [Model parameters](PARAMETERS.md) · [Reproduction guide](REPRODUCIBILITY.md)

## Quick start

Use Python 3.12 or 3.13. Run these commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py linear
```

Open `build/reproduction/linear/elife-fig3cde.png` to see how the timing of the forward and return sweeps changes as the animal crosses a field. The accompanying CSV files contain the trajectory and peak phases.

## Experiments

The ring model runs on [CANNs](https://pypi.org/project/canns/1.5.0/) tracking tasks, and the T-maze on its navigation tasks and place-cell network. `canns-lib` arrives as a CANNs dependency and is never imported directly. Each command writes to its own directory under `build/reproduction/` unless specified below.

| Command | Main output |
| --- | --- |
| `python reproduce.py linear` | Figs. 2f and 3c–e in `linear/` |
| `python reproduce.py cells` | Fig. 4 cell responses and phase maps in `cells/` |
| `python reproduce.py maze` | Fig. 5 arm sequence, probe firing and `maze/alternation.png` |
| `python reproduce.py core` | Linear, cells and maze in one run |
| `python reproduce.py phase` | Fig. 2g from 10,101 parameter pairs in `phase/phase-map.pdf`, PNG, SVG and JSON |
| `python reproduce.py fig6` | Spectra, silencing and recovery in `fig6/E2-Fig6.pdf` and three companion PDFs |
| `python reproduce.py supplements` | Appendix 1 Figs. 7–10 in `supplements/fig7.pdf` through `fig10.pdf` |
| `python reproduce.py web` | Interactive model figures in `build/web/site/studies/elife/index.html` |
| `python reproduce.py check` | Regression tests |

Use a fresh output directory for a second run, for example `python reproduce.py core --out build/second-run`. The [guide](REPRODUCIBILITY.md) describes how to recompute the grid and include experimental images.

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
