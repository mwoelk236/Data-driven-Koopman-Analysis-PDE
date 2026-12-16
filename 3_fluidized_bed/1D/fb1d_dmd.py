"""
DMD, DFT mode selection, and wave speed for the 1D fluidized bed.

Run after sim_1d.py and before sweep_tolerance_fb1d.py. No figures are made here.

DMD: the SVD of the snapshot matrix X is obtained from a QR decomposition of
X^T accumulated in chunks, as in sweep_tolerance_fb1d.py, so small relative singular
values are resolved accurately. The tolerance is chosen as the one with the
lowest one-step RMSE on the validation trajectory (largest tolerance among
equal errors), as for the EDMD variants.

Outputs
  Graphs_Mode/Ur.npy                POD basis of the chosen DMD rank (POD-EDMD coordinates)
  Test_Trial/selected_modes.npy     DFT modes that capture ENERGY of the energy (DFT-EDMD)
  Paper_Data/fb1d_dmd.npz           tolerance sweep, eigenvalues, modes, singular values
                                    (Figures 9 and 10)
  Paper_Data/fb1d_dft_energy.npz    mean energy of each DFT mode
  Paper_Data/fb1d_wave_speed.json   wave speed measured from the data (Footnote 16)
"""

import os
import json
import numpy as np
np.seterr(divide="ignore", over="ignore", invalid="ignore")   # spurious matmul warnings on macOS
EPS_GRID = np.logspace(-11, -1, 41)
ENERGY = 0.95          # energy fraction of the retained DFT modes
CHUNK = 20000          # snapshot pairs per chunk
DT = 0.01              # sampling interval [s]
T_WAVE = 15.0          # wave speed is measured over t >= T_WAVE [s]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    X = np.load(os.path.join("Test_Trial", "U_data.npy"))
    Y = np.load(os.path.join("Test_Trial", "prime_U.npy"))
    val = np.load(os.path.join("Paper_Data", "fb1d_validation.npz"))
    test = np.load(os.path.join("Paper_Data", "fb1d_test.npz"))
    x = val["x"]
    val, test = val["truth"], test["truth"]
    n, N = X.shape
    L = n * (x[1] - x[0])
    print(f"Snapshots: n = {n} grid points, N = {N} pairs, L = {L:g} cm")

    # ------------------------------------------------------------------
    # DMD: SVD of X from the QR decomposition of X^T, and C = Y X^T
    # ------------------------------------------------------------------
    R, C = None, np.zeros((n, n))
    for s in range(0, N, CHUNK):
        xs = X[:, s:s + CHUNK]
        C += Y[:, s:s + CHUNK] @ xs.T
        R = np.linalg.qr(xs.T if R is None else np.vstack([R, xs.T]), mode="r")
    _, sv, vt = np.linalg.svd(R)
    U = vt.T                                    # left singular vectors of X

    def dmd(r):
        ur = U[:, :r]
        return ur, (ur.T @ C @ ur) / sv[:r] ** 2   # A = U_r^T Y V_r Sigma_r^{-1}

    xv, yv = val[:-1].T, val[1:].T
    xt, yt = test[:-1].T, test[1:].T
    rv, rt, rk = [], [], []
    for eps in EPS_GRID:
        r = int(np.sum(sv > eps * sv[0]))
        ur, A = dmd(r)
        rv.append(rmse(ur @ (A @ (ur.T @ xv)), yv))
        rt.append(rmse(ur @ (A @ (ur.T @ xt)), yt))
        rk.append(r)
    rv, rt, rk = np.array(rv), np.array(rt), np.array(rk)
    j = int(np.max(np.where(rv <= np.nanmin(rv) * (1 + 1e-6))[0]))
    eps, r = float(EPS_GRID[j]), int(rk[j])
    ur, A = dmd(r)
    mu, W = np.linalg.eig(A)
    order = np.argsort(-np.abs(mu))
    mu, W = mu[order], W[:, order]
    Phi = ur @ W                                # DMD modes

    os.makedirs("Graphs_Mode", exist_ok=True)
    np.save(os.path.join("Graphs_Mode", "Ur.npy"), ur)
    os.makedirs("Paper_Data", exist_ok=True)
    np.savez(os.path.join("Paper_Data", "fb1d_dmd.npz"), eps=eps, rank=r, eps_grid=EPS_GRID,
             rmse_val=rv, rmse_test=rt, rank_grid=rk, eigvals=mu, modes=Phi,
             singular_values=sv, x=x)
    print(f"DMD: eps = {eps:.1e}, rank r = {r}, validation RMSE = {rv[j]:.3e}, "
          f"test RMSE = {rt[j]:.3e}")
    print(f"     largest |mu| = {np.abs(mu).max():.6f}, "
          f"eigenvalues outside the unit circle: {int(np.sum(np.abs(mu) > 1 + 1e-12))}")

    # ------------------------------------------------------------------
    # DFT energy spectrum and selected modes (Section 2.3)
    # ------------------------------------------------------------------
    energy = np.zeros(n)
    for s in range(0, N, CHUNK):
        energy += np.sum(np.abs(np.fft.fft(X[:, s:s + CHUNK], axis=0)) ** 2, axis=1)
    energy /= N
    idx = np.argsort(energy)[::-1]
    cum = np.cumsum(energy[idx]) / np.sum(energy)
    num_modes = int(np.searchsorted(cum, ENERGY) + 1)
    selected = idx[:num_modes]
    os.makedirs("Test_Trial", exist_ok=True)
    np.save(os.path.join("Test_Trial", "selected_modes.npy"), selected)
    np.savetxt(os.path.join("Test_Trial", "num_modes.csv"), np.array([num_modes]), delimiter=",")
    np.savez(os.path.join("Paper_Data", "fb1d_dft_energy.npz"), energy=energy,
             selected=selected, fraction=cum[num_modes - 1])
    freq = np.fft.fftfreq(n, d=1.0 / n).astype(int)      # Fourier index j, negative for j > n/2
    print(f"DFT: {num_modes} coefficients capture {100 * cum[num_modes - 1]:.1f}% of the energy, "
          f"largest retained |j| = {np.abs(freq[selected]).max()}, "
          f"{2 * num_modes} real coordinates")

    # ------------------------------------------------------------------
    # Wave speed from the phase shift of the Fourier coefficients
    # ------------------------------------------------------------------
    steps = val.shape[0] - 1                    # snapshot pairs per trajectory
    t_from = T_WAVE if steps * DT > T_WAVE else 0.5 * steps * DT   # short test runs
    late = (np.arange(N) % steps) * DT >= t_from
    jj = np.arange(1, n // 2)
    speeds, weights = [], []
    for s in range(0, N, CHUNK):
        cols = np.where(late[s:s + CHUNK])[0] + s
        if cols.size == 0:
            continue
        fx = np.fft.fft(X[:, cols], axis=0)[jj]
        fy = np.fft.fft(Y[:, cols], axis=0)[jj]
        dtheta = np.angle(fy * np.conj(fx))                    # phase change per step
        c = -dtheta * L / (2 * np.pi * jj[:, None] * DT)       # speed of each mode
        w = np.abs(fx) ** 2
        speeds.append(np.sum(c * w)); weights.append(np.sum(w))
    c_mean = float(np.sum(speeds) / np.sum(weights))
    with open(os.path.join("Paper_Data", "fb1d_wave_speed.json"), "w") as f:
        json.dump({"c": c_mean, "t_from": t_from, "L": float(L), "dt": DT}, f, indent=2)
    print(f"Wave speed (energy-weighted, t >= {t_from:g} s): c = {c_mean:.2f} cm/s, "
          f"angle per sampling interval 2*pi*n*c*dt/L = {2*np.pi*c_mean*DT/L:.4f} n rad")


if __name__ == "__main__":
    main()
