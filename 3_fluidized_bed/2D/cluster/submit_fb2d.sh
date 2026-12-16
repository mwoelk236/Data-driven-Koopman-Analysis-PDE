#!/bin/bash
# 2D fluidized bed on an LSF cluster: one job per trajectory (30 training,
# 1 validation, 1 test), then one job that collects the snapshots once all
# trajectories are done. Run from the 2D folder:
#     bash cluster/submit_fb2d.sh
# Set ENV to your conda environment and add a queue (#BSUB -q) if your cluster needs one.

mkdir -p logs Data_FB2D

TRAIN_SEEDS="$(seq 1 30)"
VAL_SEED=101
TEST_SEED=201
ENV=/path/to/conda/env

# ---------------------------------------------------------------------
# One simulation per seed (about 2 h each, 12 h limit)
# ---------------------------------------------------------------------
for SEED in ${TRAIN_SEEDS} ${VAL_SEED} ${TEST_SEED}; do
  bsub <<EOT
#BSUB -J fb2d_${SEED}
#BSUB -W 720
#BSUB -n 1
#BSUB -R "rusage[mem=4GB]"
#BSUB -o logs/fb2d_${SEED}.out
#BSUB -e logs/fb2d_${SEED}.err
source ~/.bashrc
conda activate ${ENV}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python sim_2d.py ${SEED}
conda deactivate
EOT
done

# ---------------------------------------------------------------------
# Collect the snapshot matrices after all simulations are done
# (the name must not start with fb2d_, or it would wait on itself)
# ---------------------------------------------------------------------
bsub -w "done(fb2d_*)" <<EOT
#BSUB -J collect_fb2d
#BSUB -W 60
#BSUB -n 1
#BSUB -R "rusage[mem=16GB]"
#BSUB -o logs/collect.out
#BSUB -e logs/collect.err
source ~/.bashrc
conda activate ${ENV}
python fb2d_collect.py
conda deactivate
EOT
