#!/bin/bash
# 2D fluidized bed analysis on an LSF cluster: DMD -> tolerance sweep -> figures,
# as three chained jobs. Run from the 2D folder, after cluster/submit_fb2d.sh:
#     bash cluster/submit_fb2d_analysis.sh
# Set ENV to your conda environment and add a queue (#BSUB -q) if your cluster needs one.
#
# If the snapshot matrices are not there yet, the first job waits for the job
# collect_fb2d. Results: Figures_FB2D/ (PNG figures, eps-sweep CSV, RMSE table
# rows) and Paper_Data/ (fb2d_*.npz/.json); printed summaries are in logs/.
#
# Memory: rusage[mem=...] is taken per core here (-n 8 x 8GB = 64 GB for the
# sweep). If your cluster counts it per job, use mem=64GB for the sweep.

mkdir -p logs
ENV=/path/to/conda/env

if [ -f Test_Trial/U_data.npy ] && [ -f Paper_Data/fb2d_test.npz ]; then
  DEP=()
else
  DEP=(-w "done(collect_fb2d)")
  echo "Snapshot matrices not found; the DMD job waits for collect_fb2d."
fi

# ---------------------------------------------------------------------
# 1) DMD, DFT mode selection, wave velocity (~15 min)
# ---------------------------------------------------------------------
bsub "${DEP[@]}" <<EOT
#BSUB -J fb2d_dmd
#BSUB -W 240
#BSUB -n 4
#BSUB -R "span[hosts=1] rusage[mem=6GB]"
#BSUB -o logs/fb2d_dmd.out
#BSUB -e logs/fb2d_dmd.err
source ~/.bashrc
conda activate ${ENV}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python fb2d_dmd.py
conda deactivate
EOT

# ---------------------------------------------------------------------
# 2) Tolerance sweep of all methods (several hours; pruned grid EDMD has
#    24,576 functions and needs about 40 GB)
# ---------------------------------------------------------------------
bsub -w "done(fb2d_dmd)" <<EOT
#BSUB -J fb2d_sweep
#BSUB -W 1440
#BSUB -n 8
#BSUB -R "span[hosts=1] rusage[mem=8GB]"
#BSUB -o logs/fb2d_sweep.out
#BSUB -e logs/fb2d_sweep.err
source ~/.bashrc
conda activate ${ENV}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python sweep_tolerance_fb2d.py
conda deactivate
EOT

# ---------------------------------------------------------------------
# 3) Figures and table rows (a few minutes)
# ---------------------------------------------------------------------
bsub -w "done(fb2d_sweep)" <<EOT
#BSUB -J fb2d_figs
#BSUB -W 60
#BSUB -n 1
#BSUB -R "rusage[mem=16GB]"
#BSUB -o logs/fb2d_figs.out
#BSUB -e logs/fb2d_figs.err
source ~/.bashrc
conda activate ${ENV}
export MPLBACKEND=Agg
python fig_fb2d.py
conda deactivate
EOT
