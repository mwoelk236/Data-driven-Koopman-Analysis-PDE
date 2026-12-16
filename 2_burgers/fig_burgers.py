"""
Figures and tables for Case Study 2 (viscous Burgers' equation).

Run after sim.py, dft_modes.py, trajectories.py, and ../common/sweep_tolerance.py.
Nothing is simulated here; all data are read from Graphs_Mode/, Test_Trial/,
and Paper_Data/.

Koopman spectrum. By the Cole-Hopf transformation, theta evolves by the heat
equation, and the initial conditions excite the Fourier modes n = 1..N_IC of
theta. The Koopman eigenvalues of u are therefore the products of the
eigenvalues mu_n = exp(-nu k_n^2 dt) of these modes, i.e., continuous-time
decay rates sum_n m_n nu k_n^2 with nonnegative integers m_n. Since
k_n = n k_1, these are integer multiples of nu k_1^2.

Discretized model. The same construction with the decay rates of the
finite-difference scheme linearized at u = 0 (periodic central second
difference, explicit Euler) gives the eigenvalues contained in the data.

Main text   Figure 4   burgers_eigenvalues
            Figure 5   burgers_modes
            Figure 6   burgers_prediction_regular (a), burgers_prediction_pruned (b)
            Table 2    burgers_rmse_table.tex
Supporting  Figure S7  burgers_stability (made by fig_burgers_stability.py)
            Figure S8  burgers_eig_errors
            Figure S9  burgers_training
            Figure S10 burgers_dft_energy
            Figure S11 burgers_eps_sweep (made by sweep_tolerance.py)
            Figure S12 burgers_eigs_discrete
            Figure S13 burgers_eigs_continuous
"""

import os
import sys
import json
import itertools
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import plot_style as ps  # noqa: E402
from burgers_model import NU, L, N_GRID, DX, X, DT, N_IC  # noqa: E402

ps.set_style()

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
OUT = "Figures_Burgers"

N_TRIALS = 20          # training trajectories in sim.py
K1 = 2 * np.pi / L
RATE1 = NU * K1**2     # slowest decay rate nu k_1^2

M_MAX = 80             # largest multiple of nu k_1^2 in the reference spectrum

TAU_PRED = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.79]
TAU_TRAIN = [0.0, 0.005, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.79]

MAKE = {
    "eigenvalues": True,
    "modes": True,
    "prediction": True,
    "rmse_table": True,
    "training": True,
    "dft_energy": True,
    "eigs_discrete": True,
    "eigs_continuous": True,
    "spectra_report": True,
}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def load_csv(path, dtype=float):
    try:
        return np.loadtxt(path, delimiter=",", dtype=dtype)
    except ValueError:
        return np.loadtxt(path, delimiter=",", dtype=complex)


def load_snapshots(name):
    """Load the snapshot matrix U_data or prime_U saved by sim.py."""
    return np.load(os.path.join("Test_Trial", name + ".npy"))


def decay_rate(mu, dt=DT):
    mu = np.asarray(mu, dtype=complex)
    return -np.log(mu).real / dt


def continuous(mu, dt=DT, min_abs=1e-8):
    mu = np.asarray(mu, dtype=complex).ravel()
    mu = mu[np.isfinite(mu) & (np.abs(mu) > min_abs)]
    return np.log(mu) / dt


def sci(x, digits=3):
    if not np.isfinite(x):
        return "--"
    mant, exp = f"{x:.{digits - 1}e}".split("e")
    return rf"${mant} \times 10^{{{int(exp)}}}$"


def dmd_operator():
    a = load_csv(os.path.join("Graphs_Mode", "A_Matrix.csv"))
    ur = load_csv(os.path.join("Graphs_Mode", "Ur.csv"))
    return a, ur


# ------------------------------------------------------------------
# Reference spectra
# ------------------------------------------------------------------
def single_mode_rates():
    """Decay rates of the Fourier modes n = 1..N_IC, analytical and discrete."""
    n = np.arange(1, N_IC + 1)
    k = n * K1
    analytical = NU * k**2
    # periodic central second difference: eigenvalue -4/dx^2 sin^2(k dx / 2)
    sigma = -NU * 4.0 / DX**2 * np.sin(k * DX / 2.0) ** 2
    discrete = -np.log(np.abs(1.0 + DT * sigma)) / DT
    return analytical, discrete


def reference_spectrum():
    """
    All products of the eigenvalues of the excited modes, i.e., decay rates
    sum_n m_n r_n with sum_n m_n n^2 <= M_MAX. Returns arrays of the
    analytical rates, the discrete rates, and the combinations m.
    """
    r_an, r_h = single_mode_rates()
    n2 = np.arange(1, N_IC + 1) ** 2
    combos = []
    ranges = [range(M_MAX // q + 1) for q in n2]
    for m in itertools.product(*ranges):
        m = np.array(m)
        s = int(m @ n2)
        if 1 <= s <= M_MAX:
            combos.append(m)
    combos = np.array(combos)
    with np.errstate(all="ignore"):
        return combos @ r_an, combos @ r_h, combos


def match_dmd():
    """
    Pair each DMD eigenvalue with the closest element of the discretized
    reference spectrum (in log scale). Returns sorted DMD rates and the
    corresponding analytical and discrete reference rates.
    """
    a, _ = dmd_operator()
    lam_dmd = np.sort(decay_rate(np.linalg.eigvals(a)))
    lam_an, lam_h, combos = reference_spectrum()
    an, hh, single = [], [], []
    for ld in lam_dmd:
        j = np.argmin(np.abs(np.log(np.abs(ld)) - np.log(lam_h)))
        an.append(lam_an[j])
        hh.append(lam_h[j])
        single.append(combos[j].sum() == 1)
    return lam_dmd, np.array(an), np.array(hh), np.array(single)


# ------------------------------------------------------------------
# Main text: DMD eigenvalues and the Koopman spectrum
# ------------------------------------------------------------------
def fig_eigenvalues():
    lam_dmd, lam_an, lam_h, single = match_dmd()
    j = np.arange(1, len(lam_dmd) + 1)
    err_an = np.abs(lam_dmd - lam_an) / lam_an
    err_h = np.abs(lam_dmd - lam_h) / lam_h
    err_h_an = np.abs(lam_h - lam_an) / lam_an

    os.makedirs(OUT, exist_ok=True)
    np.savetxt(os.path.join(OUT, "burgers_eigenvalues.csv"),
               np.column_stack([j, lam_dmd, lam_an, lam_h, lam_an / RATE1,
                                single, err_an, err_h, err_h_an]),
               delimiter=",", comments="",
               header="j,lambda_DMD,lambda_analytical,lambda_discrete,"
                      "multiple_of_nu_k1^2,single_mode,rel_err_DMD_vs_analytical,"
                      "rel_err_DMD_vs_discrete,rel_err_discrete_vs_analytical")

    print("\nDMD eigenvalues vs Koopman spectrum (rates in units of nu k_1^2):")
    print("   j   DMD/(nu k1^2)  analytical  single  DMD vs an.  DMD vs discr.")
    for row in zip(j, lam_dmd / RATE1, lam_an / RATE1, single, err_an, err_h):
        jj, d, a, s, ea, eh = row
        print(f"  {jj:2d} {d:13.4f} {a:10.0f}   {'yes' if s else ' no'}   "
              f"{ea:9.2e}   {eh:9.2e}")
    for tol in (0.01, 0.05):
        print(f"  DMD eigenvalues within {tol:.0%} of the discretized spectrum: "
              f"{np.sum(err_h < tol)} of {len(err_h)}")

    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.scatter(j, lam_an / RATE1, **ps.scatter_kw("Analytical", size=30))
    ax.scatter(j, lam_dmd / RATE1, **ps.scatter_kw("DMD", size=30))
    ax.set_yscale("log")
    ax.set_xlabel(r"Eigenvalue index $j$")
    ax.set_ylabel(r"$|\ln(\mu_j)| / (\nu \kappa_1^2 \Delta t)$")
    fig.tight_layout()
    ps.figure_legend(fig, [ax], ncol=2)
    ps.save(fig, OUT, "burgers_eigenvalues")

    # Supporting Information: relative errors
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.semilogy(j, err_h_an, "s-", color="0.5", mfc="none", ms=5, lw=1.0,
                label="Discretized model vs analytical")
    ax.semilogy(j, err_h, "x-", color=ps.METHODS["DMD"]["color"], ms=5, lw=1.0,
                label="DMD vs discretized model")
    ax.semilogy(j, err_an, "o--", color="black", mfc="none", ms=4, lw=0.8,
                label="DMD vs analytical")
    ax.set_xlabel(r"Eigenvalue index $j$")
    ax.set_ylabel("Relative error")
    fig.tight_layout()
    ps.figure_legend(fig, [ax], ncol=1)
    ps.save(fig, OUT, "burgers_eig_errors")


# ------------------------------------------------------------------
# Main text: DMD modes of the excited Fourier modes
# ------------------------------------------------------------------
def fig_modes():
    """
    For each excited Fourier mode n = 1..N_IC, the DMD mode that lies most
    closely in span{cos(k_n x), sin(k_n x)} is selected, with each DMD mode
    used at most once (assignment problem). The DMD mode is compared with its
    projection onto this span, the Koopman mode to leading order, and the
    deviation of its eigenvalue from the single-mode rate is reported.
    """
    a, ur = dmd_operator()
    with np.errstate(all="ignore"):
        mu, w = np.linalg.eig(a)
        modes = ur @ w                      # complex DMD modes
    rates = decay_rate(mu)
    _, r_h = single_mode_rates()

    # orthonormal bases of the Fourier subspaces
    bases = []
    for n in range(1, N_IC + 1):
        q, _ = np.linalg.qr(np.column_stack([np.cos(n * K1 * X), np.sin(n * K1 * X)]))
        bases.append(q)

    # alignment of every DMD mode with every Fourier subspace
    align = np.zeros((N_IC, modes.shape[1]))
    for i, q in enumerate(bases):
        for j in range(modes.shape[1]):
            phi = modes[:, j]
            align[i, j] = np.linalg.norm(q.T @ phi) / np.linalg.norm(phi)
    rows, cols = linear_sum_assignment(-align)

    fig, axes = plt.subplots(1, N_IC, figsize=(ps.FIG_WIDTH, 1.9),
                             sharex=True, sharey=True)
    for i, j in zip(rows, cols):
        n = i + 1
        phi = modes[:, j]
        # rotate the complex mode so that its real part carries most of it
        theta = 0.5 * np.angle(np.sum(phi**2))
        phi = (phi * np.exp(-1j * theta)).real
        q = bases[i]
        fit = q @ (q.T @ phi)
        scale = np.max(np.abs(fit))
        rel = abs(rates[j] - r_h[i]) / r_h[i]
        print(f"  mode n = {n}: alignment {align[i, j]:.3f}, "
              f"eigenvalue {rates[j] / RATE1:.3f} nu k1^2 "
              f"(single-mode rate {r_h[i] / RATE1:.3f}, deviation {rel:.2e})")
        ax = axes[i]
        ax.plot(X, fit / scale, color="black", lw=1.8, label="Fourier mode")
        ax.plot(X, phi / scale, **ps.line_kw("DMD"))
        ax.set_title(rf"$n = {n}$", pad=6)
        ax.set_xlim(0, L)
        ax.set_ylim(-1.3, 1.3)
    ps.shared_labels(fig, r"$x$", "Amplitude")
    fig.tight_layout(w_pad=0.5)
    ps.figure_legend(fig, axes[:1], ncol=2, below=True)
    ps.save(fig, OUT, "burgers_modes")


# ------------------------------------------------------------------
# Main text: one-step predictions and RMSE table
# ------------------------------------------------------------------
def fig_prediction():
    sets = [("burgers_prediction_regular",
             [("DMD", False), ("POD-EDMD", False), ("DFT-EDMD", False)]),
            ("burgers_prediction_pruned",
             [("DMD", False), ("EDMD", True), ("POD-EDMD", True),
              ("DFT-EDMD", True)])]
    key = {("DMD", False): "DMD", ("POD-EDMD", False): "POD_EDMD",
           ("DFT-EDMD", False): "DFT_EDMD", ("EDMD", True): "EDMD_pruned",
           ("POD-EDMD", True): "POD_EDMD_pruned",
           ("DFT-EDMD", True): "DFT_EDMD_pruned"}

    # one-step test predictions at the tolerances chosen by sweep_tolerance.py
    data = np.load(os.path.join("Paper_Data", "burgers_selected.npz"))
    truth = data["truth"]
    for name, methods in sets:
        fig, axes = plt.subplots(3, 3, figsize=(ps.FIG_WIDTH, 5.2),
                                 sharex=True, sharey=True)
        for ax, tau in zip(axes.flat, TAU_PRED):
            k = min(int(round(tau / DT)), truth.shape[0] - 1)
            ax.plot(X, truth[k], **ps.TRUTH)
            for m, pruned in methods:
                ax.plot(X, data[key[(m, pruned)]][k], **ps.line_kw(m, pruned))
            ax.set_title(rf"$t = {tau:g}$", pad=6)
            ax.set_xlim(0, L)
        lo, hi = np.min(truth), np.max(truth)
        pad = 0.15 * (hi - lo)
        axes.flat[0].set_ylim(lo - pad, hi + pad)   # shared y axis
        ps.shared_labels(fig, r"$x$", r"$u(x, t)$")
        fig.tight_layout(h_pad=1.2)
        ps.figure_legend(fig, axes, both_rows=True)
        ps.save(fig, OUT, name)


def rmse_table():
    """Rows of Table 2, with the tolerances chosen by sweep_tolerance.py."""
    with open(os.path.join("Paper_Data", "burgers_selected.json")) as fh:
        sel = json.load(fh)
    names = [("DMD", "DMD"), ("EDMD (pruned)", "EDMD_pruned"),
             ("POD-EDMD", "POD_EDMD"), ("POD-EDMD (pruned)", "POD_EDMD_pruned"),
             ("DFT-EDMD", "DFT_EDMD"), ("DFT-EDMD (pruned)", "DFT_EDMD_pruned")]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "burgers_rmse_table.tex"), "w") as fh:
        # rows only: Method & Dictionary functions & Tolerance & Rank & RMSE
        for label, key in names:
            d = sel[key]
            nf = f"{d['functions']:,}".replace(",", "{,}")
            fh.write(rf"{label} & {nf} & {sci(d['eps'], 2)} & {d['rank']} & {sci(d['rmse_test'])} \\" + "\n")
    print("\nTable 2 (tolerances chosen on the validation trajectory):")
    print(f"  {'Method':22s} {'Functions':>9s} {'eps':>8s} {'Rank':>5s}  RMSE")
    for label, key in names:
        d = sel[key]
        print(f"  {label:22s} {d['functions']:9d} {d['eps']:8.1e} {d['rank']:5d}  {d['rmse_test']:.3e}")


def fig_training():
    x = load_snapshots("U_data")
    steps = x.shape[1] // N_TRIALS + 1
    traj = x[:, :(steps - 1) * N_TRIALS].reshape(N_GRID, N_TRIALS, steps - 1)
    fig, axes = plt.subplots(3, 3, figsize=(ps.FIG_WIDTH, 5.0),
                             sharex=True, sharey=True)
    for ax, tau in zip(axes.flat, TAU_TRAIN):
        k = min(int(round(tau / DT)), steps - 2)
        for q in range(N_TRIALS):
            ax.plot(X, traj[:, q, k], lw=0.8, alpha=0.7)
        ax.set_title(rf"$t = {tau:g}$", pad=6)
        ax.set_xlim(0, L)
    ps.shared_labels(fig, r"$x$", r"$u(x, t)$")
    fig.tight_layout(h_pad=1.2)
    ps.save(fig, OUT, "burgers_training")


def fig_dft_energy():
    x = load_snapshots("U_data")
    n = x.shape[0]
    energy = np.zeros(n)
    chunk = 20000
    for s in range(0, x.shape[1], chunk):
        energy += np.sum(np.abs(np.fft.fft(x[:, s:s + chunk], axis=0)) ** 2, axis=1)
    energy /= x.shape[1]
    j = np.arange(n // 2 + 1)
    num_modes = int(np.loadtxt(os.path.join("Test_Trial", "num_modes.csv"), delimiter=","))
    retained = np.argsort(energy)[::-1][:num_modes]
    retained_folded = np.unique(np.minimum(retained, n - retained))
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.semilogy(j, energy[j], "o-", color="0.4", ms=2.5, lw=0.8, label="All modes")
    ax.semilogy(retained_folded, energy[retained_folded], "o", color="tab:red",
                ms=5, label="Retained")
    ax.set_xlabel(r"Fourier index $|n|$")
    ax.set_ylabel(r"Mean energy $|\hat{u}_n|^2$")
    ps.figure_legend(fig, [ax], ncol=2)
    fig.tight_layout()
    ps.save(fig, OUT, "burgers_dft_energy")


def _eig_sets():
    """Koopman spectrum and the eigenvalues of all methods at their chosen tolerances."""
    data = np.load(os.path.join("Paper_Data", "burgers_selected.npz"))
    keys = {("DMD", False): "DMD", ("POD-EDMD", False): "POD_EDMD",
            ("DFT-EDMD", False): "DFT_EDMD", ("EDMD", True): "EDMD_pruned",
            ("POD-EDMD", True): "POD_EDMD_pruned",
            ("DFT-EDMD", True): "DFT_EDMD_pruned"}
    sets = {k: data["eig_" + name] for k, name in keys.items()}
    # as many analytical eigenvalues as DMD eigenvalues
    lam_all, _, _ = reference_spectrum()
    lam_all = np.unique(np.round(lam_all, 10))[:len(sets[("DMD", False)])]
    sets[("Analytical", False)] = np.exp(-lam_all * DT)
    return sets


GROUPS = [
    ("(a)", [("Analytical", False), ("DMD", False), ("POD-EDMD", False),
             ("DFT-EDMD", False)]),
    ("(b)", [("Analytical", False), ("EDMD", True), ("POD-EDMD", True),
             ("DFT-EDMD", True)]),
]


def fig_eigs_discrete(zoom=(0.97, 1.002, -0.015, 0.015)):
    sets = _eig_sets()
    fig, axes = plt.subplots(1, 2, figsize=(ps.FIG_WIDTH, 3.4))
    th = np.linspace(0, 2 * np.pi, 400)
    for ax, (tag, keys) in zip(axes, GROUPS):
        axin = ax.inset_axes([0.60, 0.60, 0.37, 0.37])
        for a_ in (ax, axin):
            a_.plot(np.cos(th), np.sin(th), "k--", lw=0.8)
        for key in sorted(keys, key=lambda k: -len(sets.get(k, []))):
            if key not in sets:
                continue
            mu = np.asarray(sets[key], dtype=complex)
            kw = ps.scatter_kw(*key, size=16)
            ax.scatter(mu.real, mu.imag, **kw)
            kw.pop("label")
            axin.scatter(mu.real, mu.imag, **kw)
        axin.set_xlim(zoom[0], zoom[1])
        axin.set_ylim(zoom[2], zoom[3])
        axin.tick_params(labelsize=6)
        ax.indicate_inset_zoom(axin, edgecolor="0.5")
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$\mathrm{Re}(\mu)$")
        ax.set_ylabel(r"$\mathrm{Im}(\mu)$")
        ax.set_title(tag, loc="left", fontweight="bold", pad=4)
    fig.tight_layout()
    ps.figure_legend(fig, axes, ncol=4)
    ps.save(fig, OUT, "burgers_eigs_discrete")


def fig_eigs_continuous():
    sets = _eig_sets()
    fig, axes = plt.subplots(1, 2, figsize=(ps.FIG_WIDTH, 3.2), sharey=True)
    for ax, (tag, keys) in zip(axes, GROUPS):
        for key in sorted(keys, key=lambda k: -len(sets.get(k, []))):
            if key not in sets:
                continue
            lc = continuous(sets[key])
            ax.scatter(lc.real, lc.imag, **ps.scatter_kw(*key, size=16))
        ax.set_xscale("symlog", linthresh=1e1)
        ax.set_yscale("symlog", linthresh=1e1)
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        _sparse_symlog_xticks(ax)
        ax.set_xlabel(r"$\mathrm{Re}(\ln \mu)/\Delta t$")
        ax.set_title(tag, loc="left", fontweight="bold", pad=4)
    axes[0].set_ylabel(r"$\mathrm{Im}(\ln \mu)/\Delta t$")
    fig.tight_layout()
    ps.figure_legend(fig, axes, ncol=4)
    ps.save(fig, OUT, "burgers_eigs_continuous")


# ------------------------------------------------------------------
def _sparse_symlog_xticks(ax, step=2):
    """Ticks at every second decade on a symlog x axis, so the labels do not overlap."""
    lo, hi = ax.get_xlim()
    ticks = [0.0]
    for k in range(step, 13, step):          # 0, ±10^2, ±10^4, ... (no ±1 next to 0)
        v = 10.0 ** k
        if v <= hi:
            ticks.append(v)
        if -v >= lo:
            ticks.append(-v)
    ax.set_xticks(sorted(ticks))


def report_spectra():
    """Largest eigenvalue magnitude and number of eigenvalues with |mu| > 1 per method."""
    sets = _eig_sets()
    print("\nSpectra of the plotted models:")
    print(f"  {'method':22s} {'eigenvalues':>11s} {'max |mu|':>12s} {'|mu| > 1':>9s}")
    for key, mu in sets.items():
        mu = np.abs(np.asarray(mu))
        print(f"  {ps.label(*key):22s} {len(mu):11d} {mu.max():12.8f} {int(np.sum(mu > 1)):9d}")



if __name__ == "__main__":
    jobs = {
        "eigenvalues": fig_eigenvalues,
        "modes": fig_modes,
        "prediction": fig_prediction,
        "rmse_table": rmse_table,
        "training": fig_training,
        "dft_energy": fig_dft_energy,
        "eigs_discrete": fig_eigs_discrete,
        "eigs_continuous": fig_eigs_continuous,
        "spectra_report": report_spectra,
    }
    for name, func in jobs.items():
        if MAKE.get(name, False):
            try:
                func()
            except FileNotFoundError as err:
                print(f"Skipped {name}: missing file ({err.filename})")
