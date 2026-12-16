"""
DMD, DFT mode selection, and wave velocity for the 2D fluidized bed.

Run after fb2d_collect.py and before sweep_tolerance_fb2d.py. No figures are
made here. Same steps as fb1d_dmd.py, with the two-dimensional DFT.

Snapshots are the field phi - PHI0 on the Ny x Nx grid, stacked row by row
(index iy * Nx + ix), so n = Ny * Nx.

DMD: the SVD of the snapshot matrix X is obtained from a QR decomposition of
X^T accumulated in chunks, so small relative singular values are resolved
accurately. The tolerance is chosen as the one with the lowest one-step RMSE
on the validation trajectory (largest tolerance among equal errors).

DFT: the mean energy of each coefficient of the 2D DFT is computed over the
training snapshots, and the most energetic coefficients that together hold
ENERGY of the energy are retained (flat indices into the Ny x Nx array of
coefficients).

Wave velocity: the phase change per step of the low-wavenumber Fourier
coefficients is fitted by a translation with velocity (c_x, c_y),
-dtheta = 2 pi dt (n_x c_x / Lx + n_y c_y / Ly), weighted by the energy.

Outputs
  Graphs_Mode/Ur.npy                POD basis of the chosen DMD rank (POD-EDMD coordinates)
  Test_Trial/selected_modes.npy     retained DFT coefficients (flat indices)
  Paper_Data/fb2d_dmd.npz           tolerance sweep, eigenvalues, modes, singular values
                                    (Figures 12 and 13)
  Paper_Data/fb2d_dft_energy.npz    mean energy of each DFT coefficient (Ny x Nx)
  Paper_Data/fb2d_wave_speed.json   wave velocity measured from the data (Footnote 20)
"""

import os
import json
import numpy as np
np.seterr(divide="ignore", over="ignore", invalid="ignore")

EPS_GRID = np.logspace(-11, -1, 41)
ENERGY = 0.95          # energy fraction of the retained DFT coefficients
CHUNK = 10000          # snapshot pairs per chunk
DT = 0.01              # sampling interval [s]
T_WAVE = 15.0          # wave velocity is measured over t >= T_WAVE [s]
N_WAVE = 8             # Fourier indices |n_x|, |n_y| <= N_WAVE are used (no aliasing)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def fft2_cols(X, ny, nx):
    """2D DFT of each column of X, returned as (ny * nx, columns)."""
    return np.fft.fft2(X.reshape(ny, nx, -1), axes=(0, 1)).reshape(ny * nx, -1)


def main():
    X = np.load(os.path.join("Test_Trial", "U_data.npy"))
    Y = np.load(os.path.join("Test_Trial", "prime_U.npy"))
    val = np.load(os.path.join("Paper_Data", "fb2d_validation.npz"))
    test = np.load(os.path.join("Paper_Data", "fb2d_test.npz"))
    x, y = val["x"], val["y"]
    val, test = val["truth"], test["truth"]
    nx, ny = len(x), len(y)
    Lx, Ly = nx * (x[1] - x[0]), ny * (y[1] - y[0])
    n, N = X.shape
    assert n == nx * ny
    print(f"Snapshots: {ny} x {nx} grid, n = {n}, N = {N} pairs, "
          f"Lx = {Lx:g} cm, Ly = {Ly:g} cm", flush=True)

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
    del R, vt

    def dmd(r):
        ur = U[:, :r]
        return ur, (ur.T @ C @ ur) / sv[:r] ** 2   # A = U_r^T Y V_r Sigma_r^{-1}

    xv, yv = val[:-1].T, val[1:].T
    xt, yt = test[:-1].T, test[1:].T
    rv, rt, rk, cache = [], [], [], {}
    for eps in EPS_GRID:
        r = int(np.sum(sv > eps * sv[0]))
        if r not in cache:
            ur, A = dmd(r)
            cache[r] = (rmse(ur @ (A @ (ur.T @ xv)), yv), rmse(ur @ (A @ (ur.T @ xt)), yt))
        rv.append(cache[r][0]); rt.append(cache[r][1]); rk.append(r)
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
    np.savez(os.path.join("Paper_Data", "fb2d_dmd.npz"), eps=eps, rank=r, eps_grid=EPS_GRID,
             rmse_val=rv, rmse_test=rt, rank_grid=rk, eigvals=mu, modes=Phi,
             singular_values=sv, x=x, y=y)
    print(f"DMD: eps = {eps:.1e}, rank r = {r}, validation RMSE = {rv[j]:.3e}, "
          f"test RMSE = {rt[j]:.3e}")
    print(f"     largest |mu| = {np.abs(mu).max():.6f}, "
          f"eigenvalues outside the unit circle: {int(np.sum(np.abs(mu) > 1 + 1e-12))}",
          flush=True)
    del U, C, Phi, W, ur, A

    # ------------------------------------------------------------------
    # 2D DFT energy spectrum and retained coefficients
    # ------------------------------------------------------------------
    energy = np.zeros(n)
    for s in range(0, N, CHUNK):
        energy += np.sum(np.abs(fft2_cols(X[:, s:s + CHUNK], ny, nx)) ** 2, axis=1)
    energy /= N
    idx = np.argsort(energy)[::-1]
    cum = np.cumsum(energy[idx]) / np.sum(energy)
    num_modes = int(np.searchsorted(cum, ENERGY) + 1)
    selected = idx[:num_modes]
    os.makedirs("Test_Trial", exist_ok=True)
    np.save(os.path.join("Test_Trial", "selected_modes.npy"), selected)
    np.savetxt(os.path.join("Test_Trial", "num_modes.csv"), np.array([num_modes]), delimiter=",")
    np.savez(os.path.join("Paper_Data", "fb2d_dft_energy.npz"), energy=energy.reshape(ny, nx),
             selected=selected, fraction=cum[num_modes - 1])
    ky = np.fft.fftfreq(ny, d=1.0 / ny).astype(int)
    kx = np.fft.fftfreq(nx, d=1.0 / nx).astype(int)
    sy, sx = ky[selected // nx], kx[selected % nx]
    print(f"DFT: {num_modes} coefficients capture {100 * cum[num_modes - 1]:.1f}% of the energy, "
          f"largest retained |n_y| = {np.abs(sy).max()}, |n_x| = {np.abs(sx).max()}, "
          f"{2 * num_modes} real coordinates", flush=True)

    # ------------------------------------------------------------------
    # Wave velocity from the phase change of the Fourier coefficients
    # ------------------------------------------------------------------
    steps = val.shape[0] - 1                    # snapshot pairs per trajectory
    t_from = T_WAVE if steps * DT > T_WAVE else 0.5 * steps * DT   # short test runs
    late = (np.arange(N) % steps) * DT >= t_from
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    use = ((np.abs(KY) <= N_WAVE) & (np.abs(KX) <= N_WAVE) & ((KY != 0) | (KX != 0))).ravel()
    a = 2 * np.pi * DT * KY.ravel()[use] / Ly
    bx = 2 * np.pi * DT * KX.ravel()[use] / Lx
    M, rhs = np.zeros((2, 2)), np.zeros(2)
    for s in range(0, N, CHUNK):
        cols = np.where(late[s:s + CHUNK])[0] + s
        if cols.size == 0:
            continue
        fx = fft2_cols(X[:, cols], ny, nx)[use]
        fy = fft2_cols(Y[:, cols], ny, nx)[use]
        dtheta = np.angle(fy * np.conj(fx))     # phase change per step
        w = np.abs(fx) ** 2
        G = np.stack([a, bx])                   # -dtheta = a c_y + bx c_x
        M += (G * w.sum(axis=1)) @ G.T
        rhs += G @ np.sum(-dtheta * w, axis=1)
    c_y, c_x = np.linalg.solve(M, rhs)
    with open(os.path.join("Paper_Data", "fb2d_wave_speed.json"), "w") as f:
        json.dump({"c_y": float(c_y), "c_x": float(c_x), "t_from": t_from,
                   "Lx": float(Lx), "Ly": float(Ly), "dt": DT, "n_wave": N_WAVE}, f, indent=2)
    print(f"Wave velocity (energy-weighted, t >= {t_from:g} s, |n| <= {N_WAVE}): "
          f"c_y = {c_y:.2f} cm/s, c_x = {c_x:.2f} cm/s")


if __name__ == "__main__":
    main()
