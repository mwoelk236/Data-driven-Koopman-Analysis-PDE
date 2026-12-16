"""
Choice of the relative SVD tolerance eps for DMD and all EDMD variants.

For each method and each eps, the reduced-rank estimate is recomputed, with
exactly the encoding, scaling, dictionaries, and decoding of the main scripts.
The tolerance of each method is chosen as the one with the lowest one-step
RMSE on an independent validation trajectory, and the one-step RMSE of that
choice is then evaluated on the test trajectory. The test trajectory is not
used for the choice.

Run from a case folder after sim.py, dft_modes.py, trajectories.py
--validation, and trajectories.py, with the case as argument:

    python ../common/sweep_tolerance.py pfr        # 1_tubular_reactor
    python ../common/sweep_tolerance.py burgers    # 2_burgers

Nothing is simulated here.

Efficiency and accuracy: for each method, the triangular factor R of a QR
decomposition of Psi_X^T and the cross matrix Psi_Y Psi_X^T are accumulated
once over the training data in chunks. The singular values and left singular
vectors of Psi_X follow from the SVD of R without squaring the condition
number, so small relative singular values are resolved accurately. Every
tolerance then only requires selecting the leading singular vectors.

Outputs
  OUT/<case>_eps_sweep.csv            RMSE (validation, test) and rank per eps
  OUT/<case>_eps_sweep.pdf/.png       validation RMSE and rank against eps
  Paper_Data/<case>_selected.json     chosen eps, rank, and test RMSE per method
  Paper_Data/<case>_selected.npz      one-step test predictions and eigenvalues
                                      at the chosen eps
                                      (read by the figure script for the
                                      prediction figures and the RMSE table)
"""

import os
import sys
import json
from itertools import combinations_with_replacement
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures

import plot_style as ps

ps.set_style()

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
# Per case: output folder, snapshot matrices X and Y, and POD basis U_r
CASES = {
    "pfr": {"out": "Figures_PFR", "X": "C_data", "Y": "prime_C",
            "ur": os.path.join("Graphs_Mode", "Ur_Matrix.csv")},
    "burgers": {"out": "Figures_Burgers", "X": "U_data", "Y": "prime_U",
                "ur": os.path.join("Graphs_Mode", "Ur.csv")},
}
if len(sys.argv) < 2 or sys.argv[1] not in CASES:
    sys.exit(f"Usage: python sweep_tolerance.py <case>, with <case> one of {list(CASES)}")
CASE = sys.argv[1]
OUT = CASES[CASE]["out"]
EPS_GRID = np.logspace(-11, -1, 41)   # tolerances, four per decade
DEGREE = 2                       # degree d of the polynomial dictionaries
RADIUS = 3                       # pruning radius rho
CHUNK = 20000                    # snapshot pairs per chunk
CENTER_GRID = True               # grid coordinates are centered (DFT always, POD never)


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------
def load_snapshots(name):
    return np.load(os.path.join("Test_Trial", name + ".npy"))


def load_trajectory(fname):
    truth = np.load(os.path.join("Paper_Data", fname))["truth"]
    return truth                               # (steps, n)


# ------------------------------------------------------------------
# Dictionaries
# ------------------------------------------------------------------
def pruned_lift(a, degree=DEGREE, radius=RADIUS):
    """
    Pruned dictionary: all linear terms, and the monomials of degree 2 to d
    whose largest and smallest factor indices differ by at most the radius.
    """
    m = a.shape[0]
    rows = [a[i] for i in range(m)]
    for d in range(2, degree + 1):
        for combo in combinations_with_replacement(range(m), d):
            if max(combo) - min(combo) > radius:
                continue
            term = np.ones(a.shape[1])
            for i in combo:
                term = term * a[i]
            rows.append(term)
    return np.vstack(rows)


def full_lift(a, degree=DEGREE):
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    return poly.fit_transform(a.T).T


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
    def __init__(self, X, modes):
        self.modes = modes
        self.n = X.shape[0]
        a = self._raw(X)
        self.mean = np.mean(a, axis=1, keepdims=True)
        self.std = np.std(a, axis=1, keepdims=True) + 1e-12

    def _raw(self, X):
        c = np.fft.fft(X, axis=0)[self.modes, :]
        return np.vstack([c.real, c.imag])

    def encode(self, X):
        return (self._raw(X) - self.mean) / self.std

    def decode(self, a):
        a = a * self.std + self.mean
        r = len(self.modes)
        c = np.zeros((self.n, a.shape[1]), dtype=complex)
        c[self.modes, :] = a[:r] + 1j * a[r:]
        return np.real(np.fft.ifft(c, axis=0))


# ------------------------------------------------------------------
# Sweep
# ------------------------------------------------------------------
def accumulate(X, Y, encode, lift):
    """
    Singular values and left singular vectors of Psi_X, and Psi_Y Psi_X^T,
    accumulated over the training data in chunks (TSQR for Psi_X^T).
    """
    R = C = None
    for s in range(0, X.shape[1], CHUNK):
        with np.errstate(all="ignore"):
            px = lift(encode(X[:, s:s + CHUNK]))
            py = lift(encode(Y[:, s:s + CHUNK]))
            c = py @ px.T
        stack = px.T if R is None else np.vstack([R, px.T])
        R = np.linalg.qr(stack, mode="r")
        C = c if C is None else C + c
    _, sv, vt = np.linalg.svd(R)
    return sv, vt.T, C          # Psi_X = U diag(sv) W^T with U = vt.T


def edmd_model(X, Y, rep, lift, inputs):
    """Returns predict(eps, i) for the input trajectories, and the number of functions."""
    s, u, C = accumulate(X, Y, rep.encode, lift)
    m = rep.encode(X[:, :2]).shape[0]
    with np.errstate(all="ignore"):
        psis = [lift(rep.encode(Xin)) for Xin in inputs]

    def predict(eps, i):
        r = int(np.sum(s > eps * s[0]))
        ur = u[:, :r]
        Km = (C[:m] @ ur / s[:r] ** 2) @ ur.T        # first m rows of K
        with np.errstate(all="ignore"):
            return rep.decode(Km @ psis[i]), r

    def eigenvalues(eps):
        """Nonzero eigenvalues of K, from the reduced matrix U_r^T K U_r."""
        r = int(np.sum(s > eps * s[0]))
        ur = u[:, :r]
        with np.errstate(all="ignore"):
            return np.linalg.eigvals((ur.T @ C @ ur) / s[:r] ** 2)
    predict.eigenvalues = eigenvalues
    return predict, C.shape[0]


def dmd_model(X, Y, inputs):
    s, u, C = accumulate(X, Y, lambda a: a, lambda a: a)

    def predict(eps, i):
        r = int(np.sum(s > eps * s[0]))
        ur = u[:, :r]
        A = (ur.T @ C @ ur) / s[:r] ** 2          # U_r^T Y V_r Sigma_r^{-1}
        with np.errstate(all="ignore"):
            return ur @ (A @ (ur.T @ inputs[i])), r

    def eigenvalues(eps):
        r = int(np.sum(s > eps * s[0]))
        ur = u[:, :r]
        with np.errstate(all="ignore"):
            return np.linalg.eigvals((ur.T @ C @ ur) / s[:r] ** 2)
    predict.eigenvalues = eigenvalues
    return predict, X.shape[0]


KEYS = {("DMD", False): "DMD", ("EDMD", True): "EDMD_pruned",
        ("POD-EDMD", False): "POD_EDMD", ("POD-EDMD", True): "POD_EDMD_pruned",
        ("DFT-EDMD", False): "DFT_EDMD", ("DFT-EDMD", True): "DFT_EDMD_pruned"}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    X = load_snapshots(CASES[CASE]["X"])
    Y = load_snapshots(CASES[CASE]["Y"])
    val = load_trajectory(f"{CASE}_validation.npz")
    test = load_trajectory(f"{CASE}_one_step_regular.npz")
    inputs = [val[:-1].T, test[:-1].T]
    targets = [val[1:].T, test[1:].T]
    ur = np.loadtxt(CASES[CASE]["ur"], delimiter=",")
    modes = np.load(os.path.join("Test_Trial", "selected_modes.npy"))

    grid, pod, dft = Grid(X), POD(X, ur), DFT(X, modes)
    builders = {
        ("DMD", False): lambda: dmd_model(X, Y, inputs),
        ("EDMD", True): lambda: edmd_model(X, Y, grid, pruned_lift, inputs),
        ("POD-EDMD", False): lambda: edmd_model(X, Y, pod, full_lift, inputs),
        ("POD-EDMD", True): lambda: edmd_model(X, Y, pod, pruned_lift, inputs),
        ("DFT-EDMD", False): lambda: edmd_model(X, Y, dft, full_lift, inputs),
        ("DFT-EDMD", True): lambda: edmd_model(X, Y, dft, pruned_lift, inputs),
    }

    curves, selected = {}, {}
    predictions = {"truth": test}
    print(f"\nTolerance selection ({CASE}) on the validation trajectory")
    print(f"  {'method':22s} {'functions':>9s} {'eps':>8s} {'rank':>5s} "
          f"{'val. RMSE':>10s} {'test RMSE':>10s}")
    for key, build in builders.items():
        predict, p = build()
        rv, rt, rk = [], [], []
        for eps in EPS_GRID:
            pv, r = predict(eps, 0)
            pt, _ = predict(eps, 1)
            rv.append(rmse(pv, targets[0]))
            rt.append(rmse(pt, targets[1]))
            rk.append(r)
        rv, rt, rk = np.array(rv), np.array(rt), np.array(rk)
        # lowest validation error; among (numerically) equal errors, the
        # largest tolerance, i.e., the smallest rank
        j = int(np.max(np.where(rv <= np.nanmin(rv) * (1 + 1e-6))[0]))
        pt, r = predict(EPS_GRID[j], 1)
        predictions[KEYS[key]] = np.vstack([test[:1], pt.T])
        predictions["eig_" + KEYS[key]] = predict.eigenvalues(EPS_GRID[j])
        curves[key] = (rv, rt, rk, j)
        selected[KEYS[key]] = {"eps": float(EPS_GRID[j]), "rank": int(r),
                               "functions": int(p), "rmse_validation": float(rv[j]),
                               "rmse_test": float(rt[j])}
        print(f"  {ps.label(*key):22s} {p:9d} {EPS_GRID[j]:8.1e} {r:5d} "
              f"{rv[j]:10.3e} {rt[j]:10.3e}")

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ps.FIG_WIDTH, 2.8))
    for key, (rv, rt, rk, j) in curves.items():
        st = ps.METHODS[key[0]]
        kw = dict(color=st["color"], marker=st["marker"], ms=3.5, lw=1.0,
                  mfc="none" if key[1] else st["color"], label=ps.label(*key))
        ax1.loglog(EPS_GRID, rv, **kw)
        ax2.semilogx(EPS_GRID, rk, **kw)
        # chosen tolerance of this method
        ax1.plot(EPS_GRID[j], rv[j], marker="*", color=st["color"], ms=11,
                 mec="black", mew=0.6, ls="none", zorder=5)
    for ax in (ax1, ax2):
        ax.set_xlabel(r"Tolerance $\varepsilon$")
    ax1.set_ylabel("One-step RMSE (validation)")
    ax2.set_ylabel("Rank")
    ax2.set_yscale("log")
    ax1.set_title("(a)", loc="left", fontweight="bold", pad=6)
    ax2.set_title("(b)", loc="left", fontweight="bold", pad=6)
    fig.tight_layout()
    ps.figure_legend(fig, [ax1], ncol=3)
    ps.save(fig, OUT, f"{CASE}_eps_sweep")


if __name__ == "__main__":
    main()
