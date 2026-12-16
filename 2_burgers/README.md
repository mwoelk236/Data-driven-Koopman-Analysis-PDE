# Case Study 2: Viscous Burgers' equation

Simulation, Koopman approximation, and figures for Section 4 and Section S2 of the paper.

## Run

Run the scripts in this order from this folder.

```
python sim.py                                   # training data (20 trajectories) and DMD
python dft_modes.py                             # DFT modes that capture 95% of the energy
python trajectories.py --validation             # validation trajectory (seed 43)
python trajectories.py                          # test trajectory (seed 42)
python ../common/sweep_tolerance.py burgers     # all methods, tolerance chosen on the validation trajectory
python fig_burgers.py                           # figures and Table 2 -> Figures_Burgers/
python fig_burgers_stability.py                 # stability region of the scheme
```

The whole sequence takes about one minute. The training data use the random seed 0.

## Files

| File | Content |
|---|---|
| `burgers_model.py` | Model parameters, initial conditions through the Cole–Hopf transformation, and finite-difference scheme |
| `sim.py` | Training trajectories, snapshot matrices, reduced-rank DMD |
| `dft_modes.py` | Selection of the retained DFT modes |
| `trajectories.py` | Validation and test trajectories |
| `fig_burgers.py` | Koopman spectrum, DMD modes, all other figures, and the rows of Table 2 |
| `fig_burgers_stability.py` | Stability region of the finite-difference scheme |

## Figures and tables

| Paper | Output in `Figures_Burgers/` | Script |
|---|---|---|
| Figure 4 | `burgers_eigenvalues` | `fig_burgers.py` |
| Figure 5 | `burgers_modes` | `fig_burgers.py` |
| Figure 6 | `burgers_prediction_regular`, `burgers_prediction_pruned` | `fig_burgers.py` |
| Table 2 | `burgers_rmse_table.tex` | `fig_burgers.py` |
| Figure S7 | `burgers_stability` | `fig_burgers_stability.py` |
| Figure S8 | `burgers_eig_errors` | `fig_burgers.py` |
| Figure S9 | `burgers_training` | `fig_burgers.py` |
| Figure S10 | `burgers_dft_energy` | `fig_burgers.py` |
| Figure S11 | `burgers_eps_sweep` | `sweep_tolerance.py` |
| Figures S12, S13 | `burgers_eigs_discrete`, `burgers_eigs_continuous` | `fig_burgers.py` |

## Numerical precision

EDMD on the grid values and POD-EDMD with the full dictionary retain singular values down to about $10^{-9}$ relative to the largest, where their validation errors vary little with the tolerance. Their chosen tolerances, errors, and eigenvalues outside the unit circle can therefore differ between machines and linear algebra libraries. The DMD results (Figures 4 and 5), the dictionary sizes, and the errors of the pruned POD and DFT representations do not depend on this.

## Generated data

The scripts write intermediate data to `Test_Trial/`, `Graphs_Mode/`, and `Paper_Data/`. The snapshot matrices in `Test_Trial/` take about 260 MB and are not part of the repository.
