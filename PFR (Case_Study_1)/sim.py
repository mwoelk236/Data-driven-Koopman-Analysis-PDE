"""
Case Study 1 (tubular reactor): training data and DMD.

Simulates the training trajectories, forms the snapshot pairs of the
deviations from the discrete steady state within each trajectory, and
computes reduced-rank DMD with the tolerance chosen on the validation
trajectory (Section 3.4). The analytical and DMD modes saved here are
plotted in Figure 1.

Outputs
  Test_Trial/C_data.npy, prime_C.npy   snapshot matrices X and Y
  Graphs_Mode/Ur_Matrix.csv            POD modes U_r
  Graphs_Mode/A_Matrix.csv             reduced DMD operator A_tilde
  Graphs_Mode/Phi_PDE.csv, Phi_DMD.csv first ten analytical and DMD modes
"""

import os
import numpy as np

from pfr_model import (XI, N_IC, model_parameters, eigen_value_finder,
                       theta_modes, chi_modes, steady_state_solution,
                       build_initial_condition, discrete_steady_state, simulate)

np.random.seed(0)          # training initial conditions

TRIALS = 20                # training trajectories
TOL = 10 ** -7.5           # = 3.2e-8, DMD tolerance chosen on the validation trajectory
N_PLOT = 10                # modes shown in Figure 1


def compute_dmd(X, Y, tol):
    """Reduced-rank DMD (11). Returns eigenvalues and modes sorted by |mu|, A_tilde, and U_r."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    r = int(np.sum(s > tol * s[0]))
    print(f"DMD rank r = {r}")
    Ur = U[:, :r]
    Vr = Vt[:r, :].T
    A_tilde = Ur.T @ Y @ Vr @ np.diag(1.0 / s[:r])
    mu, W = np.linalg.eig(A_tilde)
    Phi = Ur @ W
    idx = np.argsort(-np.abs(mu))
    return mu[idx], Phi[:, idx], A_tilde, Ur


k, da, pe = model_parameters()
kn = eigen_value_finder(N_IC, pe)
chi = chi_modes(theta_modes(kn, pe, N_IC), pe)
c_ss = steady_state_solution(da, pe)          # analytical, for the initial conditions
c_ss_h = discrete_steady_state(da, pe)        # discrete, for the deviations

# ------------------------------------------------------------------
# Training data
# ------------------------------------------------------------------
trajectories = []
for q in range(TRIALS):
    c0 = build_initial_condition(chi, N_IC, c_ss)
    trajectories.append(simulate(c0, da, pe) - c_ss_h[None, :])

# Snapshot pairs within each trajectory, so that no pair connects the end of
# one trajectory with the initial condition of the next
C_data = np.hstack([traj[:-1, :].T for traj in trajectories])
prime_C = np.hstack([traj[1:, :].T for traj in trajectories])
del trajectories

os.makedirs("Test_Trial", exist_ok=True)
np.save(os.path.join("Test_Trial", "C_data.npy"), C_data)
np.save(os.path.join("Test_Trial", "prime_C.npy"), prime_C)

# ------------------------------------------------------------------
# DMD
# ------------------------------------------------------------------
mu, Phi, A_tilde, Ur = compute_dmd(C_data, prime_C, TOL)

os.makedirs("Graphs_Mode", exist_ok=True)
np.savetxt(os.path.join("Graphs_Mode", "Ur_Matrix.csv"), Ur, delimiter=",")
np.savetxt(os.path.join("Graphs_Mode", "A_Matrix.csv"), A_tilde, delimiter=",")

# Analytical and DMD modes for Figure 1, normalized to a maximum of 1, with the
# signs of the DMD modes aligned with the analytical modes
kn_plot = eigen_value_finder(N_PLOT, pe)
Phi_PDE = np.exp(pe * XI / 2)[:, None] * (np.cos(kn_plot * XI[:, None])
                                          + (pe / (2 * kn_plot)) * np.sin(kn_plot * XI[:, None]))
Phi_PDE = Phi_PDE / np.max(np.abs(Phi_PDE), axis=0)

Phi_DMD = Phi[:, :N_PLOT].real
Phi_DMD = Phi_DMD / np.max(np.abs(Phi_DMD), axis=0)
for i in range(N_PLOT):
    if np.dot(Phi_PDE[:, i], Phi_DMD[:, i]) < 0:
        Phi_DMD[:, i] *= -1

np.savetxt(os.path.join("Graphs_Mode", "Phi_PDE.csv"), Phi_PDE, delimiter=",")
np.savetxt(os.path.join("Graphs_Mode", "Phi_DMD.csv"), Phi_DMD, delimiter=",")
