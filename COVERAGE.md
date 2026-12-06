# Core results and their code

The simulations use the official CANNs models through the [eLife model adapters](reproductions/core/elife_canns.py). The NumPy reference is selectable in both the simulation and website build commands.

Panel numbers refer to the [eLife Version of Record](https://doi.org/10.7554/eLife.87055.4). The [reproduction guide](REPRODUCIBILITY.md) gives the commands for the simulations and the interactive study.

| Result | Model and readout | Interactive figure |
|---|---|---|
| 1D tracking regimes (Fig. 2) | [alpha_slice.py](reproductions/tracking/alpha_slice.py) simulates the trajectories. [elife_slice_assets.py](reproductions/tracking/elife_slice_assets.py) pairs them with the published phase diagram. | Vary input strength at fixed adaptation to compare a traveling wave, oscillatory tracking, and smooth tracking. The background is the published Fig. 2g. |
| Phase precession and procession (Fig. 3) | [elife_linear.py](reproductions/tracking/elife_linear.py) integrates the place-cell network. [joint_study.py](reproductions/tracking/joint_study.py) extracts the probe cell’s firing peaks and phases. | Follow population activity, single-cell firing rate, and firing phase over the same place-field crossing. |
| Unimodal and bimodal firing (Fig. 4) | [bimodal.py](reproductions/tracking/bimodal.py) runs the [released cell analysis](author/fig4/fig4gh.py). [phase_spike_counts.py](reproductions/tracking/phase_spike_counts.py) samples spikes for the web comparison. | Compare model phase histograms and rasters with the single-cell recordings in Wang et al., Fig. 3A. |
| Forward–backward sweeps on a linear track (Figs. 3–4) | [population_comparison.py](reproductions/tracking/population_comparison.py) aligns the simulated population activity by theta phase. | Compare the two propagation directions with the linear-track recordings in Wang et al., Fig. 1B. |
| Alternating arm sweeps in a T-maze (Fig. 5) | [alternation.py](reproductions/tmaze/alternation.py) simulates arm sweeps, [maze_movie.py](reproductions/tmaze/maze_movie.py) exports the activity fields, and [maze_comparison.py](reproductions/tmaze/maze_comparison.py) decodes position. | Follow firing rate and adaptation on successive cycles, then compare decoded arm identity with the W-maze recording in Kay et al., Fig. 4A. |
