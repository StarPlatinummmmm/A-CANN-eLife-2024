# Model parameters

The ring represents position in radians. The T-maze uses a two-dimensional sheet with a mask for the arms and junction. Each simulation uses the time and rate scales listed below.

| Protocol | Settings |
| --- | --- |
| Linear track, Figs. 2f and 3 | 512 cells, excitation width 0.4 rad, τ = 3 ms, τᵥ = 144 ms, Δt = 0.3 ms, input α = 0.19, speed 0.55 a/τᵥ |
| Tracking and phase coding | Fig. 2f uses adaptation m̄ = 150 and firing gain 5. Fig. 3 uses m̄ = 145 and gain 1. The update coefficient is m = m̄ τ/τᵥ. |
| Fig. 2g | α = 0.050–0.160 in increments of 0.001, m = 0.90–1.80 in increments of 0.01 |
| Interactive tracking | m = 1.35, α = 0.074, 0.115 or 0.154, speed 0.0014533 rad/ms |
| Fig. 4g–h | m̄ = 150 or 151.2, speed 0.5 a/τᵥ, Poisson seed 42. The last two of four laps enter the analysis. |
| Fig. 5 | 256 × 256 grid, m = 3.8, τ = 3 ms, τᵥ = 50τ, Δt = 0.1τ, input noise SD 0.01, seed 87055 |
| T-maze cue | Stem speed 0.00124 rad per τ and lateral offset −0.02 rad |
| Fig. 6 | m = 3.23 and 3.03. Pulse durations are 60, 100, 150, 200, 250 and 275 ms. |

The plotted rate scales are 5,000 Hz per model unit for Fig. 3 and 20,000 for the Fig. 5 probes. The Fig. 4 phase histogram uses a display origin shifted by 155°. Its heatmaps pool all 512 cells following Source Code 1.

The Fig. 5 CANNs backend drives a geodesic place-cell network on the navigation task, so its connectivity follows walkable paths. `--backend numpy` keeps the released periodic Euclidean sheet with activity confined to the maze mask.

[Parameter table](validation/parameters.json) · [Ring](reproductions/tracking/elife_linear.py) · [Maze](reproductions/tmaze/alternation.py) · [Spectral protocol](reproductions/tracking/robust_phase.py)
