"""
Collect the 2D fluidized bed trajectories into the snapshot matrices.

Run after all sim_2d.py jobs have finished (cluster/submit_fb2d.sh runs it as
the last job). Same format as sim_1d.py for the one-dimensional bed.

Each snapshot is the field phi - PHI0 on the 64 x 64 grid, stacked row by row
(numpy order, y index first), so n = Ny * Nx = 4096.

Outputs
  Test_Trial/U_data.npy, prime_U.npy   training snapshot pairs, formed within each trajectory
  Paper_Data/fb2d_validation.npz       validation trajectory, key "truth" (steps, n)
  Paper_Data/fb2d_test.npz             test trajectory, key "truth" (steps, n)
"""

import os
import numpy as np

TRAIN_SEEDS = list(range(1, 31))   # 30 training trajectories
VAL_SEED = 101
TEST_SEED = 201
PHI0 = 0.57                        # snapshots are phi - PHI0


def path(seed):
    return os.path.join("Data_FB2D", f"fb2d_seed{seed}.npz")


def snapshots(seed):
    phi = np.load(path(seed))["phi"]               # (steps, Ny, Nx)
    return phi.reshape(phi.shape[0], -1) - PHI0    # (steps, n)


def main():
    seeds = TRAIN_SEEDS + [VAL_SEED, TEST_SEED]
    missing = [s for s in seeds if not os.path.exists(path(s))]
    if missing:
        raise SystemExit(f"missing trajectories for seeds {missing}; rerun those jobs first")
    steps = {s: np.load(path(s))["phi"].shape[0] for s in seeds}
    if len(set(steps.values())) != 1:
        raise SystemExit(f"trajectories have different lengths: {steps}")

    U_list, P_list = [], []
    for s in TRAIN_SEEDS:
        traj = snapshots(s)
        U_list.append(traj[:-1].T)
        P_list.append(traj[1:].T)
    U_data = np.hstack(U_list); del U_list
    prime_U = np.hstack(P_list); del P_list
    os.makedirs("Test_Trial", exist_ok=True)
    np.save(os.path.join("Test_Trial", "U_data.npy"), U_data)
    np.save(os.path.join("Test_Trial", "prime_U.npy"), prime_U)
    print(f"Training pairs: {U_data.shape[1]}, n = {U_data.shape[0]}")
    del U_data, prime_U

    os.makedirs("Paper_Data", exist_ok=True)
    for name, s in (("validation", VAL_SEED), ("test", TEST_SEED)):
        d = np.load(path(s))
        np.savez(os.path.join("Paper_Data", f"fb2d_{name}.npz"), truth=snapshots(s),
                 t=d["t"], x=d["x"], y=d["y"], seed=s)
        print(f"Saved Paper_Data/fb2d_{name}.npz (seed {s})")


if __name__ == "__main__":
    main()
