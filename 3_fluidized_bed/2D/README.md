# Case Study 3: Two-dimensional fluidized bed

Simulation of the two-fluid model, Koopman approximation, and figures for Section 5.5 and Section S4 of the paper.

## Run

Run the scripts in this order from this folder.

```
python sim_2d.py <seed>          # one trajectory, for the seeds 1 to 30 (training), 101 (validation), and 201 (test)
python fb2d_collect.py           # snapshot matrices and the validation and test trajectories
python fb2d_dmd.py               # DMD (tolerance chosen on the validation trajectory), POD basis, 2D DFT modes, bubble velocity
python sweep_tolerance_fb2d.py   # all methods, tolerance chosen on the validation trajectory, test errors, eigenvalues
python fig_fb2d.py               # figures and Table 5 -> Figures_FB2D/ (PNG)
```

One trajectory takes about 2 h, and the tolerance selection needs about 40 GB of memory and several hours, so the paper results were computed on a cluster. The folder `cluster/` has the job scripts for an LSF cluster. `submit_fb2d.sh` runs one job per trajectory and then `fb2d_collect.py`, and `submit_fb2d_analysis.sh` runs the three analysis scripts as chained jobs. Set the conda environment (and a queue, if required) at the top of each script.

```
bash cluster/submit_fb2d.sh
bash cluster/submit_fb2d_analysis.sh
```

## Files

| File | Content |
|---|---|
| `sim_2d.py` | Two-fluid model and fractional-step scheme with the Poisson equation for the pressure correction, one trajectory |
| `fb2d_collect.py` | Snapshot matrices of the training trajectories, validation and test trajectories |
| `fb2d_dmd.py` | DMD and its modes and eigenvalues, POD basis for POD-EDMD, retained 2D DFT coefficients, bubble velocity |
| `sweep_tolerance_fb2d.py` | DMD and the EDMD variants for each tolerance, choice of the tolerance, test errors. Version of `../1D/sweep_tolerance_fb1d.py` with the 3 x 3 neighborhood dictionary on the grid values and the 2D DFT |
| `fig_fb2d.py` | All figures of Section 5.5 and S4, and the rows of Table 5 |
| `cluster/` | Job scripts for an LSF cluster |

## Figures and tables

| Paper | Output in `Figures_FB2D/` | Script |
|---|---|---|
| Figure 8 | `fb2d_training` | `fig_fb2d.py` |
| Figure 12 | `fb2d_dmd_frequencies` | `fig_fb2d.py` |
| Figure 13 | `fb2d_modes` | `fig_fb2d.py` |
| Figure 14 | `fb2d_prediction` | `fig_fb2d.py` |
| Table 5 | `fb2d_rmse_table.tex` | `fig_fb2d.py` |
| Figure S19 | `fb2d_dft_energy` | `fig_fb2d.py` |
| Figure S20 | `fb2d_eps_sweep` | `fig_fb2d.py` |
| Figures S21, S22 | `fb2d_eigs_discrete`, `fb2d_eigs_continuous` | `fig_fb2d.py` |

## Generated data

The scripts write the fields of each trajectory to `Data_FB2D/`, and the snapshot matrices (about 4 GB) and intermediate results to `Test_Trial/`, `Graphs_Mode/`, and `Paper_Data/`. None of these are part of the repository.
