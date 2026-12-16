"""
Choice of the relative SVD tolerance eps for DMD and all EDMD variants.

For each method and each eps, the reduced-rank estimate is recomputed, with
exactly the encoding, scaling, dictionaries, and decoding of the main scripts.
The tolerance of each method is chosen as the one with the lowest one-step
RMSE on an independent validation trajectory, and the one-step RMSE of that
choice is then evaluated on the test trajectory. The test trajectory is not
used for the choice.

Fluidized bed (2D) version. Run after fb2d_collect.py and fb2d_dmd.py. Nothing
is simulated here. The tolerance of DMD is chosen in the same way as for the
EDMD variants. Same as the 1D version (../1D/sweep_tolerance_fb1d.py), except:
  - pruned EDMD on the grid values keeps the products of values in the same
    3 x 3 neighborhood of the periodic grid (horizontal, vertical, and
    diagonal neighbors), instead of index distance <= RADIUS; the POD and DFT
    coordinates are pruned by index distance as before
  - the DFT coordinates are coefficients of the 2D DFT
  - the full quadratic dictionary is built directly, in the order of
    sklearn's PolynomialFeatures
  - larger chunks (MAX_ENTRIES), and the matrices are freed as early as possible
Memory: the pruned grid dictionary has about 6 n functions (n = 4096 gives
24,576), and its accumulation needs about 40 GB. Run on a cluster node.

Differences from common/sweep_tolerance.py (as in the 1D version):
  - snapshots are read from .npy files
  - the pruned dictionary is built from precomputed index pairs (vectorized)
  - the chunk size adapts to the number of dictionary functions
  - the RMSE over all tolerances is accumulated over the singular directions,
    so each method costs about one prediction instead of one per tolerance
  - full quadratic dictionaries with more than MAX_FULL functions are not
    computed and are reported as infeasible (the pruned variants are)
  - POD_MAX and DFT_MAX can cap the POD and DFT coordinates (None: no cap)
  - eigenvalues are computed only for ranks up to MAX_EIG_RANK

Efficiency and accuracy: for each method, the triangular factor R of a QR
decomposition of Psi_X^T and the cross matrix Psi_Y Psi_X^T are accumulated
once over the training data in chunks. The singular values and left singular
vectors of Psi_X follow from the SVD of R without squaring the condition
number, so small relative singular values are resolved accurately. Every
tolerance then only requires selecting the leading singular vectors.

Outputs
  OUT/<case>_eps_sweep.csv            RMSE (validation, test) and rank per eps
                                      (plotted by fig_fb2d.py, Figure S20)
  Paper_Data/<case>_selected.json     chosen eps, rank, and test RMSE per method
  Paper_Data/<case>_selected.npz      one-step test predictions and eigenvalues
                                      at the chosen eps
                                      (read by the figure script for the
                                      prediction figures and the RMSE table)
"""

import os
import sys
import json
import time
import numpy as np
import scipy.linalg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
import plot_style as ps  # noqa: E402

np.seterr(divide="ignore", over="ignore", invalid="ignore")   # spurious matmul warnings on macOS

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
CASE = "fb2d"                    # file prefix
OUT = "Figures_FB2D"
EPS_GRID = np.logspace(-11, -1, 41)   # tolerances, four per decade
DEGREE = 2                       # degree d of the polynomial dictionaries
RADIUS = 3                       # pruning radius of the POD and DFT coordinates
MAX_ENTRIES = 2.5e8              # chunk rows x dictionary functions per chunk (memory)
CENTER_GRID = True               # grid coordinates are centered (DFT always, POD never)
UR_FILE = os.path.join("Graphs_Mode", "Ur.npy")   # POD basis written by fb2d_dmd.py
POD_MAX = None                   # None: all r POD coordinates of the DMD, as in Case Studies 1 and 2
DFT_MAX = None                   # None: all DFT coordinates for 95% of the energy (fb2d_dmd.py)
MAX_FULL = 25000                 # full dictionaries larger than this are reported as infeasible
MAX_EIG_RANK = 25000             # eigenvalues are skipped above this rank (eig of an r x r matrix)
GRID_SHAPE = None                # (Ny, Nx), set in main() from the test trajectory


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------
def load_snapshots(name):
    return np.load(os.path.join("Test_Trial", name + ".npy"))


def load_trajectory(fname):
    return np.load(os.path.join("Paper_Data", fname))["truth"]     # (steps, n)


# ------------------------------------------------------------------
# Dictionaries
# ------------------------------------------------------------------
_PAIRS = {}


def pruned_lift(a, degree=DEGREE, radius=RADIUS):
    """
    Pruned dictionary of degree 2: all linear terms, then a_i a_j for
    i <= j <= i + radius, in the same order as in common/sweep_tolerance.py.
    """
    if degree != 2:
        raise ValueError("vectorized pruned lift implemented for degree 2")
    m = a.shape[0]
    key = (m, radius)
    if key not in _PAIRS:
        I = [i for i in range(m) for j in range(i, min(i + radius, m - 1) + 1)]
        J = [j for i in range(m) for j in range(i, min(i + radius, m - 1) + 1)]
        _PAIRS[key] = (np.array(I), np.array(J))
    I, J = _PAIRS[key]
    return np.vstack([a, a[I] * a[J]])


def full_lift(a, degree=DEGREE):
    """
    All monomials of degree 1 and 2, in the order of sklearn's PolynomialFeatures
    (include_bias=False): a_i, then a_i a_j for i <= j in row-major order.
    """
    if degree != 2:
        raise ValueError("full lift implemented for degree 2")
    I, J = np.triu_indices(a.shape[0])
    return np.vstack([a, a[I] * a[J]])


def neighbor_pairs(ny, nx):
    """
    Index pairs (i, j), i <= j, of grid points in the same 3 x 3 neighborhood of
    the periodic grid: each point with itself and with its 8 neighbors, every
    unordered pair once (5 ny nx pairs). Grid index = iy * nx + ix.
    """
    idx = np.arange(ny * nx).reshape(ny, nx)
    I, J = [idx.ravel()], [idx.ravel()]
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):     # half of the 8 neighbors
        nb = np.roll(np.roll(idx, -dy, axis=0), -dx, axis=1)   # point (iy + dy, ix + dx)
        I.append(idx.ravel()); J.append(nb.ravel())
    I, J = np.concatenate(I), np.concatenate(J)
    lo, hi = np.minimum(I, J), np.maximum(I, J)
    order = np.lexsort((hi, lo))
    return lo[order], hi[order]


def grid_pruned_lift(a):
    """All grid values, then the products of values in the same 3 x 3 neighborhood."""
    key = ("grid2d",) + tuple(GRID_SHAPE)
    if key not in _PAIRS:
        _PAIRS[key] = neighbor_pairs(*GRID_SHAPE)
    I, J = _PAIRS[key]
    return np.vstack([a, a[I] * a[J]])


# ------------------------------------------------------------------
# Representations: encode (field -> scaled coordinates) and decode
# ------------------------------------------------------------------
class Grid:
    def __init__(self, X):
        self.mean = np.mean(X, axis=1, keepdims=True) if CENTER_GRID else 0.0
        self.std = np.std(X, axis=1, keepdims=True) + 1e-12

    def encode(self, X):
        return (X - self.mean) / self.std

    def decode(self, a):
        return a * self.std + self.mean


class POD:
    def __init__(self, X, ur):
        self.ur = ur
        z = ur.T @ X
        self.std = np.std(z, axis=1, keepdims=True)
        self.std[self.std == 0] = 1.0

    def encode(self, X):
        return (self.ur.T @ X) / self.std

    def decode(self, a):
        return self.ur @ (a * self.std)


class DFT:
    """Retained coefficients of the 2D DFT (flat indices into the Ny x Nx array)."""
    def __init__(self, X, modes, shape):
        self.modes = modes
        self.shape = shape
        self.n = X.shape[0]
        a = np.hstack([self._raw(X[:, s:s + 10000]) for s in range(0, X.shape[1], 10000)])
        self.mean = np.mean(a, axis=1, keepdims=True)
        self.std = np.std(a, axis=1, keepdims=True) + 1e-12

    def _raw(self, X):
        ny, nx = self.shape
        c = np.fft.fft2(X.reshape(ny, nx, -1), axes=(0, 1)).reshape(ny * nx, -1)[self.modes, :]
        return np.vstack([c.real, c.imag])

    def encode(self, X):
        return (self._raw(X) - self.mean) / self.std

    def decode(self, a):
        a = a * self.std + self.mean
        r = len(self.modes)
        ny, nx = self.shape
        c = np.zeros((self.n, a.shape[1]), dtype=complex)
        c[self.modes, :] = a[:r] + 1j * a[r:]
        return np.real(np.fft.ifft2(c.reshape(ny, nx, -1), axes=(0, 1))).reshape(self.n, -1)


# ------------------------------------------------------------------
# Sweep
# ------------------------------------------------------------------
def accumulate(X, Y, encode, lift):
    """
    Singular values and left singular vectors of Psi_X, and Psi_Y Psi_X^T,
    accumulated over the training data in chunks (TSQR for Psi_X^T).
    """
    with np.errstate(all="ignore"):
        p = lift(encode(X[:, :2])).shape[0]
    chunk = int(np.clip(MAX_ENTRIES / p, 2000, 20000))
    print(f"    {p} functions, chunks of {chunk} snapshot pairs", flush=True)
    R = C = None
    for s in range(0, X.shape[1], chunk):
        with np.errstate(all="ignore"):
            px = lift(encode(X[:, s:s + chunk]))
            py = lift(encode(Y[:, s:s + chunk]))
            if C is None:
                C = py @ px.T
            else:
                C += py @ px.T
        del py
        stack = px.T if R is None else np.vstack([R, px.T])
        del px, R
        R = np.linalg.qr(stack, mode="r")
        del stack
    # left singular vectors of Psi_X are the right singular vectors of R
    _, sv, vt = scipy.linalg.svd(R, overwrite_a=True, check_finite=False)
    del R
    return sv, vt.T, C          # Psi_X = U diag(sv) W^T with U = vt.T


def edmd_model(X, Y, rep, lift, inputs, targets):
    """
    RMSE curves over EPS_GRID for the input trajectories, and functions for the
    prediction and the eigenvalues at a given rank. The prediction of rank r is
    sum_{i<r} (C[:m] u_i)(u_i^T psi)/s_i^2, accumulated over the singular directions.
    """
    s, u, C = accumulate(X, Y, rep.encode, lift)
    m = rep.encode(X[:, :2]).shape[0]
    G = C[:m] @ u                                   # (m, p)
    with np.errstate(all="ignore"):
        H = [u.T @ lift(rep.encode(Xin)) for Xin in inputs]   # (p, steps)
    ranks = np.array([int(np.sum(s > eps * s[0])) for eps in EPS_GRID])

    def curves():
        out = []
        for i, target in enumerate(targets):
            acc = np.zeros((m, H[i].shape[1]))
            r_prev, rm = 0, np.empty(len(EPS_GRID))
            for j in np.argsort(ranks, kind="stable"):
                r = ranks[j]
                if r > r_prev:
                    with np.errstate(all="ignore"):
                        acc += (G[:, r_prev:r] / s[r_prev:r] ** 2) @ H[i][r_prev:r]
                    r_prev = r
                rm[j] = rmse(rep.decode(acc), target)
            out.append(rm)
        return out, ranks

    def predict(r, i):
        with np.errstate(all="ignore"):
            return rep.decode((G[:, :r] / s[:r] ** 2) @ H[i][:r])

    def eigenvalues(r):
        """Nonzero eigenvalues of K, from the reduced matrix U_r^T K U_r."""
        if r > MAX_EIG_RANK:
            print(f"    rank {r} > MAX_EIG_RANK, eigenvalues skipped")
            return np.array([])
        ur = u[:, :r]
        with np.errstate(all="ignore"):
            return np.linalg.eigvals((ur.T @ C @ ur) / s[:r] ** 2)
    return curves, predict, eigenvalues, C.shape[0]


def dmd_model(X, Y, inputs, targets):
    s, u, C = accumulate(X, Y, lambda a: a, lambda a: a)
    ranks = np.array([int(np.sum(s > eps * s[0])) for eps in EPS_GRID])

    def predict(r, i):
        ur = u[:, :r]
        A = (ur.T @ C @ ur) / s[:r] ** 2          # U_r^T Y V_r Sigma_r^{-1}
        with np.errstate(all="ignore"):
            return ur @ (A @ (ur.T @ inputs[i]))

    def curves():
        out = []
        for i, target in enumerate(targets):
            cache = {}
            rm = np.empty(len(EPS_GRID))
            for j, r in enumerate(ranks):
                if r not in cache:
                    cache[r] = rmse(predict(r, i), target)
                rm[j] = cache[r]
            out.append(rm)
        return out, ranks

    def eigenvalues(r):
        ur = u[:, :r]
        with np.errstate(all="ignore"):
            return np.linalg.eigvals((ur.T @ C @ ur) / s[:r] ** 2)
    return curves, predict, eigenvalues, X.shape[0]


KEYS = {("DMD", False): "DMD", ("EDMD", True): "EDMD_pruned",
        ("POD-EDMD", False): "POD_EDMD", ("POD-EDMD", True): "POD_EDMD_pruned",
        ("DFT-EDMD", False): "DFT_EDMD", ("DFT-EDMD", True): "DFT_EDMD_pruned"}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    X = load_snapshots("U_data")
    Y = load_snapshots("prime_U")
    val = load_trajectory(f"{CASE}_validation.npz")
    test = load_trajectory(f"{CASE}_test.npz")
    global GRID_SHAPE
    d = np.load(os.path.join("Paper_Data", f"{CASE}_test.npz"))
    GRID_SHAPE = (len(d["y"]), len(d["x"]))
    print(f"Grid {GRID_SHAPE[0]} x {GRID_SHAPE[1]}, {X.shape[1]} training pairs", flush=True)
    inputs = [val[:-1].T, test[:-1].T]
    targets = [val[1:].T, test[1:].T]
    ur = np.load(UR_FILE)
    ur_pod = ur[:, :POD_MAX] if POD_MAX else ur
    modes_all = np.load(os.path.join("Test_Trial", "selected_modes.npy"))
    modes = modes_all[:DFT_MAX // 2] if DFT_MAX else modes_all   # most energetic first
    np.save(os.path.join("Test_Trial", "selected_modes_used.npy"), modes)
    sv = np.load(os.path.join("Paper_Data", f"{CASE}_dmd.npz"))["singular_values"]
    energy = np.load(os.path.join("Paper_Data", f"{CASE}_dft_energy.npz"))["energy"]
    pod_frac = np.sum(sv[:ur_pod.shape[1]] ** 2) / np.sum(sv ** 2)
    dft_frac = np.sum(energy.ravel()[modes]) / np.sum(energy)
    print(f"POD coordinates: {ur_pod.shape[1]} of the DMD rank {ur.shape[1]}, "
          f"{100 * pod_frac:.1f}% of the energy")
    print(f"DFT coordinates: {2 * len(modes)} ({len(modes)} of {len(modes_all)} coefficients), "
          f"{100 * dft_frac:.1f}% of the energy")
    infeasible = {}
    for key, m in ((("POD-EDMD", False), ur_pod.shape[1]), (("DFT-EDMD", False), 2 * len(modes))):
        p_full = (m + 1) * (m + 2) // 2 - 1
        if p_full > MAX_FULL:
            infeasible[key] = p_full
            print(f"{ps.label(*key)}: full dictionary on {m} coordinates would have {p_full} "
                  f"functions (> MAX_FULL = {MAX_FULL}), reported as infeasible")

    grid, pod, dft = Grid(X), POD(X, ur_pod), DFT(X, modes, GRID_SHAPE)
    builders = {
        ("DMD", False): lambda: dmd_model(X, Y, inputs, targets),
        ("EDMD", True): lambda: edmd_model(X, Y, grid, grid_pruned_lift, inputs, targets),
        ("POD-EDMD", False): lambda: edmd_model(X, Y, pod, full_lift, inputs, targets),
        ("POD-EDMD", True): lambda: edmd_model(X, Y, pod, pruned_lift, inputs, targets),
        ("DFT-EDMD", False): lambda: edmd_model(X, Y, dft, full_lift, inputs, targets),
        ("DFT-EDMD", True): lambda: edmd_model(X, Y, dft, pruned_lift, inputs, targets),
    }

    curves, selected = {}, {}
    predictions = {"truth": test}
    print(f"\nTolerance selection ({CASE}) on the validation trajectory")
    print(f"  {'method':22s} {'functions':>9s} {'eps':>8s} {'rank':>5s} "
          f"{'val. RMSE':>10s} {'test RMSE':>10s} {'|mu|>1':>6s}")
    for key, p_inf in infeasible.items():
        builders.pop(key)
        selected[KEYS[key]] = {"functions": int(p_inf), "infeasible": True}
    for key, build in builders.items():
        t0 = time.time()
        get_curves, predict, eigenvalues, p = build()
        (rv, rt), rk = get_curves()
        # lowest validation error; among (numerically) equal errors, the
        # largest tolerance, i.e., the smallest rank
        j = int(np.max(np.where(rv <= np.nanmin(rv) * (1 + 1e-6))[0]))
        r = int(rk[j])
        pt = predict(r, 1)
        mu = eigenvalues(r)
        predictions[KEYS[key]] = np.vstack([test[:1], pt.T])
        predictions["eig_" + KEYS[key]] = mu
        curves[key] = (rv, rt, rk, j)
        n_out = int(np.sum(np.abs(mu) > 1 + 1e-12)) if mu.size else -1
        selected[KEYS[key]] = {"eps": float(EPS_GRID[j]), "rank": r,
                               "functions": int(p), "rmse_validation": float(rv[j]),
                               "rmse_test": float(rt[j]), "eig_outside_unit_circle": n_out}
        print(f"  {ps.label(*key):22s} {p:9d} {EPS_GRID[j]:8.1e} {r:5d} "
              f"{rv[j]:10.3e} {rt[j]:10.3e} {n_out:6d}   ({time.time()-t0:.0f}s)", flush=True)
        del get_curves, predict, eigenvalues, pt, mu      # free the matrices before the next method

    os.makedirs("Paper_Data", exist_ok=True)
    with open(os.path.join("Paper_Data", f"{CASE}_selected.json"), "w") as f:
        json.dump(selected, f, indent=2)
    np.savez(os.path.join("Paper_Data", f"{CASE}_selected.npz"), **predictions)

    os.makedirs(OUT, exist_ok=True)
    header, cols = ["eps"], [EPS_GRID]
    for key, (rv, rt, rk, _) in curves.items():
        name = KEYS[key]
        header += [f"rmse_val_{name}", f"rmse_test_{name}", f"rank_{name}"]
        cols += [rv, rt, rk]
    np.savetxt(os.path.join(OUT, f"{CASE}_eps_sweep.csv"), np.column_stack(cols),
               delimiter=",", header=",".join(header), comments="")


if __name__ == "__main__":
    main()
