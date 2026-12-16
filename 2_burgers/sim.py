"""
Case Study 2 (Burgers' equation): training data and DMD.

Simulates the training trajectories, forms the snapshot pairs within each
trajectory, and computes reduced-rank DMD with the tolerance chosen on the
validation trajectory (Section 4.4). The DMD eigenvalues and modes are
analyzed in fig_burgers.py.

Outputs
  Test_Trial/U_data.npy, prime_U.npy   snapshot matrices X and Y
  Graphs_Mode/Ur.csv                   POD modes U_r
  Graphs_Mode/A_Matrix.csv             reduced DMD operator A_tilde
"""

import os
import numpy as np

from burgers_model import fourier_bases, build_initial_condition, simulate

np.random.seed(0)          # training initial conditions

TRIALS = 20                # training trajectories
TOL = 10 ** -4.5           # = 3.2e-5, DMD tolerance chosen on the validation trajectory

basis, deriv = fourier_bases()
trajectories = [simulate(build_initial_condition(basis, deriv)) for _ in range(TRIALS)]

# Snapshot pairs within each trajectory, so that no pair connects the end of
# one trajectory with the initial condition of the next
U_data = np.hstack([traj[:-1, :].T for traj in trajectories])
prime_U = np.hstack([traj[1:, :].T for traj in trajectories])
del trajectories

os.makedirs("Test_Trial", exist_ok=True)
np.save(os.path.join("Test_Trial", "U_data.npy"), U_data)
np.save(os.path.join("Test_Trial", "prime_U.npy"), prime_U)

# Reduced-rank DMD (11)
U, s, Vt = np.linalg.svd(U_data, full_matrices=False)
r = int(np.sum(s > TOL * s[0]))
print(f"DMD rank r = {r}")
Ur = U[:, :r]
Vr = Vt[:r, :].T
A_tilde = Ur.T @ prime_U @ Vr @ np.diag(1.0 / s[:r])

os.makedirs("Graphs_Mode", exist_ok=True)
np.savetxt(os.path.join("Graphs_Mode", "Ur.csv"), Ur, delimiter=",")
np.savetxt(os.path.join("Graphs_Mode", "A_Matrix.csv"), A_tilde, delimiter=",")
