# Figure and movie coverage

Figure numbers refer to the [eLife Version of Record](https://doi.org/10.7554/eLife.87055.4). A publisher archive copy supplies a visual target for each item. It does not establish that the original simulation has been rerun.

| Published item | Generating source or reconstruction | Available verification |
|---|---|---|
| Figure 1a–c | Conceptual drawing of place fields, theta sequences and spike phases | Published plate. An editable drawing was not identified. |
| Figure 2a–b | Original model schematic and model ingredients | Published plate. The website uses the paper's panel a, supplemented with new circuit/normalization diagrams. |
| Figure 2c–f | author/fig2cd.m, fig2e.m, fig2f.m | Archived Octave outputs. Python reintegration of Fig. 2f. |
| Figure 2g–i | author/fig2ghi.m, omega_simulate.m. scripts/paper_phase_grid.m supplies the table-2 axes for panel g. | Released sweep bounds and axis orientation differ from the published panel. Original published plate and three independently integrated conditions are available. |
| Figure 3a–b | fig3b.m for the trajectory. Activity snapshots can be sampled from elife_linear.integrate. | Original composite, numerical trajectory and synchronized activity profiles available. |
| Figure 3c–e | fig3cde.m, elife_linear.py, joint_study.py | Population, probe activity and phase events on the same clock. The two-second window is a website display choice. |
| Figure 4a–h | fig4/fig4ade.m, fig4bdf.m, fig4c.m, Ar_ratio.m, fig4gh.py | Original model scripts, Octave manifests and headless Python export. Website spike counts use explicitly seeded Poisson sampling. |
| Figure 5a–d | Schematic in the published plate. fig5bcd.m, alternation.py and maze_movie.py reproduce model activity and probe readouts. | Missing expectation2 helper replaced with population-vector decoding. The reproduction seed and event bounds are recorded in code. |
| Figure 6a–c | Single-cell and population spectra, speed dependence and transient silencing | Published plate. Per-panel source and original analysis choices were not identified in the code release. |
| Appendix 1, Fig. 1 | Sweep length versus input width and adaptation | Published plate. Original sweep/analysis script unavailable. |
| Appendix 1, Fig. 2 | Mean offsets and theoretical phase boundary | Published plate. Table-2 interactive sweep and the released frequency sweep address different quantities. |
| Appendix 1, Fig. 3 | Forward/backward bump amplitude ratio and mean bump height | fig4/Ar_ratio.m and fig4c.m cover a related measurement. Complete appendix-panel generator unavailable. |
| Appendix 1, Figs. 4–5 | Variable silencing duration and bimodal phase shifts after silencing | Both published plates. Original perturbation/phase-readout scripts unavailable. |
| Appendix 1, Fig. 6 | Open-field 2D bump trajectory and pooled phase-position distribution | Published plate. The generic 2D network class is included under author/fig4/CANN_mod/. No panel-specific driver identified. |
| Appendix 1, Fig. 7 | Population firing during a sweep | Published plate. Original analysis and aggregation window unavailable. |
| Appendix 1, Fig. 8 | Heterogeneous recurrent weights and phase distributions | Published plate. Panel-specific realization and classifier unavailable. |
| Appendix 1, Fig. 9 | Tracking and phase shift with a 10 ms membrane time constant | Published plate. Original panel script unavailable. |
| Appendix 1, Fig. 10 | Delayed and anticipative tracking at weak adaptation, phase diagram | Published plate. Released omega_simulate.m implements state classification. Original appendix sweep driver unavailable. |
| Videos 1–4 | scripts/model_movies.py renders three tracking regimes, bidirectional and predominantly forward sweeps, and the T-maze sweep from simulated activity. | Independent renderings. All four published MP4s are separately hash-checked. reference/video_bursting_activity.m is a related renderer from the authors’ earlier NeurIPS supplementary material. |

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
