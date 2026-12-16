# Case Study 3: One-dimensional fluidized bed

Simulation of the two-fluid model, Koopman approximation, and figures for Sections 5.1 to 5.4 and Section S3 of the paper.

## Run

Run the scripts in this order from this folder, from a terminal (the trajectories are simulated in parallel processes).

```
python sim_1d.py                 # 20 training (seeds 1 to 20), 1 validation (seed 101), and 1 test (seed 201) trajectory
python fb1d_dmd.py               # DMD (tolerance chosen on the validation trajectory), POD basis, DFT modes, wave speed
python sweep_tolerance_fb1d.py     # all methods, tolerance chosen on the validation trajectory, test errors, eigenvalues
python fig_fb1d.py               # figures and Table 4 -> Figures_FB1D/ (PNG)
```

The long run of Section S3.2 is separate and is not used for the Koopman analysis.

```
python long_run_1d.py            # training trajectory 1 continued to 200 s -> Long_Run/
python fig_fb1d_long.py          # Figure S14
```

## Files

| File | Content |
|---|---|
| `sim_1d.py` | Two-fluid model, fractional-step scheme, training, validation, and test trajectories |
| `fb1d_dmd.py` | DMD and its modes and eigenvalues, POD basis for POD-EDMD, retained DFT modes, wave speed |
| `sweep_tolerance_fb1d.py` | DMD and the EDMD variants for each tolerance, choice of the tolerance, test errors. Version of `common/sweep_tolerance.py` for 3000 grid points (vectorized pruned dictionary, adaptive chunks, full dictionaries that are too large reported as infeasible) |
| `fig_fb1d.py` | All figures of Section 5.4 and S3 except Figure S14, and the rows of Table 4 |
| `long_run_1d.py` | Long run to 200 s |
| `fig_fb1d_long.py` | Figure of the long run |

## Figures and tables

| Paper | Output in `Figures_FB1D/` | Script |
|---|---|---|
| Figure 7 | `fb1d_training` | `fig_fb1d.py` |
| Figure 9 | `fb1d_dmd_frequencies` | `fig_fb1d.py` |
| Figure 10 | `fb1d_modes` | `fig_fb1d.py` |
| Figure 11 | `fb1d_prediction_pruned` | `fig_fb1d.py` |
| Table 4 | `fb1d_rmse_table.tex` | `fig_fb1d.py` |
| Figure S14 | `fb1d_long` | `fig_fb1d_long.py` |
| Figure S15 | `fb1d_dft_energy` | `fig_fb1d.py` |
| Figure S16 | `fb1d_eps_sweep` | `fig_fb1d.py` |
| Figures S17, S18 | `fb1d_eigs_discrete`, `fb1d_eigs_continuous` | `fig_fb1d.py` |

## Run time and memory

The trajectories take a few minutes each and run in parallel on all cores. `fb1d_dmd.py` takes a few minutes. `sweep_tolerance_fb1d.py` is dominated by EDMD on the grid values (14,994 dictionary functions) and takes roughly 15 to 45 minutes with up to about 12 GB of memory. The long run takes about ten times as long as one 20 s trajectory.

## Generated data

The scripts write the full fields to `Data_FB1D/` (and `Long_Run/`), and the snapshot matrices and intermediate results to `Test_Trial/`, `Graphs_Mode/`, and `Paper_Data/`. None of these are part of the repository.
