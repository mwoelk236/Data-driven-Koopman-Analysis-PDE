"""
Case Study 1 (tubular reactor): validation and test trajectories.

    python trajectories.py --validation   # validation trajectory (seed 43)
    python trajectories.py                # test trajectory (seed 42)

Both are generated in the same way as the training trajectories in sim.py,
from initial conditions that are independent of the training data. The
validation trajectory is used only to choose the tolerances, and the test
trajectory only for the reported errors (sweep_tolerance.py).

Outputs
  Paper_Data/pfr_validation.npz        validation trajectory ("truth")
  Paper_Data/pfr_one_step_regular.npz  test trajectory ("truth")
"""

import os
import sys
import numpy as np

from pfr_model import (N_IC, model_parameters, eigen_value_finder, theta_modes,
                       chi_modes, steady_state_solution, build_initial_condition,
                       discrete_steady_state, simulate)

VALIDATION = "--validation" in sys.argv
np.random.seed(43 if VALIDATION else 42)

k, da, pe = model_parameters()
kn = eigen_value_finder(N_IC, pe)
chi = chi_modes(theta_modes(kn, pe, N_IC), pe)
c_ss = steady_state_solution(da, pe)
c_ss_h = discrete_steady_state(da, pe)

c0 = build_initial_condition(chi, N_IC, c_ss)
trajectory = simulate(c0, da, pe) - c_ss_h[None, :]     # (time steps, grid points)

os.makedirs("Paper_Data", exist_ok=True)
name = "pfr_validation.npz" if VALIDATION else "pfr_one_step_regular.npz"
np.savez(os.path.join("Paper_Data", name), truth=trajectory)
print(f"Saved Paper_Data/{name}")
