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

This repository reproduces the core model results and interactive figures from our [2024 eLife paper](https://doi.org/10.7554/eLife.87055.4). In a continuous attractor network of place cells, firing-rate adaptation pushes the activity bump away from recently active locations while a moving position input draws it back. The same mechanism gives rise to five results:

- **1D tracking phase diagram.** The interactive study pairs the published phase diagram with simulations at three input strengths, illustrating traveling waves, oscillatory tracking, and smooth tracking.
- **Phase precession and procession.** As the animal crosses a place field, forward and backward sweeps shift the firing peak of the same cell toward earlier and later theta phases, respectively.
- **Unimodal and bimodal firing.** Adaptation suppresses firing on the return sweep, changing whether a place cell has one or two peaks in its theta-phase distribution.
- **Forward–backward sweeps on a linear track.** The decoded population position advances ahead of the animal and then reverses within a theta cycle.
- **Alternating arm sweeps in a T-maze.** Adaptation persists in the arm just swept, favoring the opposite arm on the next cycle.

## Run the model

The simulations use the official [CANNs](https://pypi.org/project/canns/1.5.0/) models `CANN1D_SFA` and `CANN2D_SFA` with the integration conventions of the published figures. The default tasks use [canns-lib](https://pypi.org/project/canns-lib/0.12.0/) spatial agents for the moving position input and polygonal environments for the T-maze. The demonstration movies use its trajectory plots to show the cue alongside the decoded activity. Use `--backend numpy` to run the independent reference solver.

From the repository root, run the linear-track model to generate the tracking and phase-coding figures and their numerical traces:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproductions/tracking/elife_linear.py --out build/linear
```

See the [reproduction guide](REPRODUCIBILITY.md) to build the interactive figures, and the [result-to-code map](COVERAGE.md) to find the simulation and readout for each result.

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
