"""
Long run of the one-dimensional bed (Section S3.2): the first training
trajectory continued to 200 s, to examine whether the waves stop merging and
approach a traveling wave. Not used for the Koopman analysis.

    python long_run_1d.py

Uses simulate() of sim_1d.py with a longer end time and writes the fields to
Long_Run/, so the training data in Data_FB1D/ are not touched. Takes about
ten times as long as one 20 s trajectory. Prints the number of waves (minima
of phi below PHI_WAVE) every PRINT_EVERY seconds. The figure is made by
fig_fb1d_long.py.

Output
  Long_Run/fb1d_seed1.npz   full fields over 200 s
"""

import os
import numpy as np

import sim_1d

SEED = 1                 # same initial condition as training trajectory 1
T_END = 200.0            # simulated time [s]
OUT_DIR = "Long_Run"
PHI_WAVE = 0.45          # a wave is counted where phi has a minimum below this value
PRINT_EVERY = 10.0       # [s]


def n_waves(f):
    """Number of local minima of the periodic profile f below PHI_WAVE."""
    m = (f < np.roll(f, 1)) & (f <= np.roll(f, -1)) & (f < PHI_WAVE)
    return int(m.sum())


if __name__ == "__main__":
    sim_1d.T_end = T_END
    sim_1d.DATA_DIR = OUT_DIR
    sim_1d.simulate(SEED)

    d = np.load(os.path.join(OUT_DIR, f"fb1d_seed{SEED}.npz"))
    t, phi = d["t"], d["phi"]
    print("\n  t (s)   waves   min phi   max phi")
    for k in range(0, len(t), int(round(PRINT_EVERY / (t[1] - t[0])))):
        print(f"  {t[k]:6.1f}   {n_waves(phi[k]):5d}   {phi[k].min():.3f}     {phi[k].max():.3f}")
    print(f"  largest phi over the run: {phi.max():.3f}")
