# Case Study 1: Tubular reactor with first-order reaction

Simulation, Koopman approximation, and figures for Section 3 and Section S1 of the paper.

## Run

Run the scripts in this order from this folder.

```
python sim.py                       # training data (20 trajectories) and DMD
python dft_modes.py                 # DFT modes that capture 95% of the energy
python trajectories.py --validation # validation trajectory (seed 43)
python trajectories.py              # test trajectory (seed 42)
python sweep_tolerance.py           # all methods, tolerance chosen on the validation trajectory
python fig_pfr.py                   # figures and Table 1 -> Figures_PFR/
```

`sim.py` takes about half a minute. `sweep_tolerance.py` takes the longest, as it fits all six methods for 41 tolerances.

## Files

| File | Content |
|---|---|
| `pfr_model.py` | Model parameters, analytical solution, and finite-difference scheme |
| `sim.py` | Training trajectories, snapshot matrices, reduced-rank DMD |
| `dft_modes.py` | Selection of the retained DFT modes |
| `trajectories.py` | Validation and test trajectories |
| `sweep_tolerance.py` | DMD and the five EDMD variants for each tolerance, choice of the tolerance, test RMSE |
| `fig_pfr.py` | All figures and the rows of Table 1 |
| `plot_style.py` | Shared plotting style |

## Figures and tables

| Paper | Output in `Figures_PFR/` | Script |
|---|---|---|
| Figure 1 | `pfr_modes` | `fig_pfr.py` |
| Figure 2 | `pfr_decay_rates` | `fig_pfr.py` |
| Figure 3 | `pfr_prediction_regular`, `pfr_prediction_pruned` | `fig_pfr.py` |
| Table 1 | `pfr_rmse_table.tex` | `fig_pfr.py` |
| Figure S1 | `pfr_eig_errors` | `fig_pfr.py` |
| Figure S2 | `pfr_training` | `fig_pfr.py` |
| Figure S3 | `pfr_dft_energy` | `fig_pfr.py` |
| Figure S4 | `pfr_eps_sweep` | `sweep_tolerance.py` |
| Figures S5, S6 | `pfr_eigs_discrete`, `pfr_eigs_continuous` | `fig_pfr.py` |

## Numerical precision

The one-step errors of DMD and of the pruned POD dictionary are of the order of $10^{-9}$, and the tolerances of DMD, EDMD on the grid values, and POD-EDMD with the full dictionary retain singular values down to $10^{-10}$ relative to the largest. These quantities are at the limit of double precision, so their values, the tolerance chosen for DMD, and the eigenvalues of the ill-conditioned EDMD matrices outside the unit circle can differ between machines and linear algebra libraries. The DMD modes and eigenvalues (Figures 1, 2, and S1), the dictionary sizes and ranks, and the errors of the DFT representations do not depend on this.

## Generated data

The scripts write intermediate data to `Test_Trial/`, `Graphs_Mode/`, and `Paper_Data/`. The snapshot matrices in `Test_Trial/` take about 1.6 GB and are not part of the repository.

## Requirements

numpy, scipy, matplotlib, scikit-learn
