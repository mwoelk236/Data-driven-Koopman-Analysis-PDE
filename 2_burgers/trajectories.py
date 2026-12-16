"""
Case Study 2 (Burgers' equation): validation and test trajectories.

    python trajectories.py --validation   # validation trajectory (seed 43)
    python trajectories.py                # test trajectory (seed 42)

Both are generated in the same way as the training trajectories in sim.py,
from initial conditions that are independent of the training data. The
validation trajectory is used only to choose the tolerances, and the test
trajectory only for the reported errors (sweep_tolerance.py).

Outputs
  Paper_Data/burgers_validation.npz        validation trajectory ("truth")
  Paper_Data/burgers_one_step_regular.npz  test trajectory ("truth")
"""

import os
import sys
import numpy as np

from burgers_model import fourier_bases, build_initial_condition, simulate

VALIDATION = "--validation" in sys.argv
np.random.seed(43 if VALIDATION else 42)

basis, deriv = fourier_bases()
trajectory = simulate(build_initial_condition(basis, deriv))   # (time steps, grid points)

os.makedirs("Paper_Data", exist_ok=True)
name = "burgers_validation.npz" if VALIDATION else "burgers_one_step_regular.npz"
np.savez(os.path.join("Paper_Data", name), truth=trajectory)
print(f"Saved Paper_Data/{name}")
