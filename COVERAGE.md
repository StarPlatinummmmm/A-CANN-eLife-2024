# Figure and movie coverage

Panel numbers follow the [eLife Version of Record](https://doi.org/10.7554/eLife.87055.4). Each figure and video has a published reference copy. The tables identify the simulations we can rerun from the released code, the outputs we have checked, and the panels available only as published artwork. For commands and reference hashes, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Main Figures & Videos

| Published item | Source or reconstruction | What you can check |
|---|---|---|
| Figure 1a–c | Conceptual illustration of place fields, theta sequences and spike phases | The published plate preserves the illustration. The source archive does not include an editable drawing. |
| Figure 2a–b | Published model schematic and components | The website uses panel a alongside new diagrams of recurrent connectivity and divisive normalization. |
| Figure 2c–f | `author/fig2cd.m`, `fig2e.m`, `fig2f.m` | The Octave output hashes cover these panels. Figure 2f also has a separate Python integration. |
| Figure 2g–i | `author/fig2ghi.m` and `omega_simulate.m` generate the frequency sweep. `scripts/paper_phase_grid.m` uses the axes from Appendix 1, Table 2 for panel g. | The released sweep differs from the published panel in its bounds and axis orientation. Compare the published plate with the three independently simulated conditions on the website. |
| Figure 3a–b | `fig3b.m` generates the trajectory. Sample `elife_linear.integrate` for activity snapshots. | Compare the original composite with the numerical trajectory and synchronized activity profiles. |
| Figure 3c–e | `fig3cde.m`, `elife_linear.py`, `joint_study.py` | The website displays two seconds of population activity, probe firing and phase events on a common clock. |
| Figure 4a–h | `author/fig4/` contains `fig4ade.m`, `fig4bdf.m`, `fig4c.m`, `Ar_ratio.m` and `fig4gh.py`. | The release includes the model scripts. The reproduction provides Octave output hashes and a headless Python export. The website samples spike counts from a Poisson process with a fixed seed. |
| Figure 5a–d | The published plate includes the schematic. `fig5bcd.m`, `alternation.py` and `maze_movie.py` generate the model activity and probe readouts. | We use population-vector decoding in place of the missing `expectation2` helper. The reproduction code records the seed and event boundaries. |
| Figure 6a–c | Published single-cell and population spectra, speed dependence and transient silencing | The plate supplies the reference. The source archive does not specify the panel-level scripts or the original analysis choices. |
| Videos 1–4 | `scripts/model_movies.py` renders the three tracking regimes, bidirectional and predominantly forward sweeps, and T-maze sweeps from simulated activity. | Compare the four independent renderings with the four hash-verified published MP4s. A related NeurIPS supplementary renderer is included at `reference/video_bursting_activity.m`. |

## Appendix Figures

| Appendix 1 item | Quantity shown | Source and coverage |
|---|---|---|
| Fig. 1 | Sweep length versus input width and adaptation | Published plate. The release does not include the parameter sweep or its analysis script. |
| Fig. 2 | Mean offsets and theoretical phase boundary | Published plate. The interactive Table 2 sweep and the released frequency sweep measure different quantities. |
| Fig. 3 | Forward/backward bump amplitude ratio and mean bump height | Published plate. `fig4/Ar_ratio.m` and `fig4c.m` cover a related measurement, but only part of the analysis needed for this panel. |
| Figs. 4–5 | Variable silencing duration and bimodal phase shifts after silencing | Both published plates are available. The release omits the perturbation and phase-readout scripts. |
| Fig. 6 | Open-field 2D bump trajectory and pooled phase–position distribution | Published plate. `author/fig4/CANN_mod/` contains the generic 2D network class, but the archive lacks a driver for this panel. |
| Fig. 7 | Population firing during a sweep | Published plate. The original analysis and aggregation window are undocumented. |
| Fig. 8 | Heterogeneous recurrent weights and phase distributions | Published plate. The specific weight realization and classifier are unavailable. |
| Fig. 9 | Tracking and phase shift with a 10 ms membrane time constant | Published plate. The release does not include this parameter run’s driver. |
| Fig. 10 | Delayed and anticipative tracking under weak adaptation | The published phase diagram is available. `omega_simulate.m` implements state classification, but the archive omits the appendix sweep driver. |

## Interactive website

| Site section | Code and inputs |
|---|---|
| Circuit, normalization and adaptation | elife_slice_assets.py crops Fig. 2a from the official PDF. model_circuit.py draws the ring matrix, shared inhibitory pool and adaptation response. |
| Linear-track and T-maze connectivity | connection_maps.py, using the maze centerlines defined by alternation.maze_mask. |
| Three dynamical regimes | elife_slice_assets.py calls alpha_slice.simulate, writes frames and renders the initial poster. alpha-slice.js draws bump and input against absolute ring coordinates. |
| Population, probe and phase animation | elife_linear.py and joint_study.py integrate the published model. joint.js draws three views from one frame clock. |
| Single-cell comparison | phase_spike_counts.py and spike_comparison.py, Wang Fig. 3A. |
| Population comparison | population_comparison.py integrates the network and defines phase windows. The experimental side uses Wang Fig. 1B's linear-track column. |
| Maze fields r and V | alternation.py and maze_movie.py write synchronized fields, probe traces, posters, sprite sheets and encoded movies. |
| Maze comparison | maze_comparison.py computes the simulated position posterior. Matched time segments from Kay Fig. 4A provide the W-maze recording. |
