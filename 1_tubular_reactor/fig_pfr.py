"""
Figures and tables for Case Study 1 (tubular reactor).

Run after sim.py, dft_modes.py, trajectories.py, and ../common/sweep_tolerance.py.
Nothing is simulated here; all data are read from Graphs_Mode/, Test_Trial/,
and Paper_Data/.

Main text   Figure 1   pfr_modes
            Figure 2   pfr_decay_rates
            Figure 3   pfr_prediction_regular (a), pfr_prediction_pruned (b)
            Table 1    pfr_rmse_table.tex
Supporting  Figure S1  pfr_eig_errors
            Figure S2  pfr_training
            Figure S3  pfr_dft_energy
            Figure S4  pfr_eps_sweep (made by sweep_tolerance.py)
            Figure S5  pfr_eigs_discrete
            Figure S6  pfr_eigs_continuous
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import plot_style as ps  # noqa: E402
from pfr_model import N_GRID, XI, DTAU, model_parameters, discrete_steady_state  # noqa: E402

ps.set_style()

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
OUT = "Figures_PFR"

N_TRIALS = 20          # training trajectories in sim.py

N_MODES_PLOT = 10
# times shown in the prediction figures (3 x 3 grid)
TAU_PRED = [0.001, 0.003, 0.005, 0.01, 0.025, 0.05, 0.10, 0.15, 0.24]
TAU_TRAIN = [0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.10, 0.15, 0.24]

# Which figures to make
MAKE = {
    "modes": True,
    "decay_rates": True,
    "eig_errors": True,
    "prediction": True,
    "rmse_table": True,
    "training": True,
    "dft_energy": True,
    "eigs_discrete": True,
    "eigs_continuous": True,
    "spectra_report": True,
}

# Relative-error thresholds for counting matching eigenvalues
MATCH_TOL = [0.01, 0.05]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def load_csv(path, dtype=float):
    try:
        return np.loadtxt(path, delimiter=",", dtype=dtype)
    except ValueError:
        return np.loadtxt(path, delimiter=",", dtype=complex)


def load_snapshots(name):
    """Load the snapshot matrix C_data or prime_C saved by sim.py."""
    return np.load(os.path.join("Test_Trial", name + ".npy"))


def dmd_eigs_all():
    """All r DMD eigenvalues, computed from the saved reduced operator A_tilde."""
    return np.linalg.eigvals(load_csv(os.path.join("Graphs_Mode", "A_Matrix.csv")))


def pair_dmd_with_modes(lam_dmd, n_show):
    """Pair DMD decay rates with modes 1, 2, ... by rank order (Footnote 4)."""
    lam_dmd = np.sort(np.asarray(lam_dmd, dtype=float))
    out = np.full(n_show, np.nan)
    m = min(n_show, len(lam_dmd))
    out[:m] = lam_dmd[:m]
    return out


def decay_rate(mu, dt=DTAU):
    """Continuous-time decay rate -Re(ln mu)/dt of discrete-time eigenvalues."""
    mu = np.asarray(mu, dtype=complex)
    return -np.log(mu).real / dt


def continuous(mu, dt=DTAU, min_abs=1e-8):
    mu = np.asarray(mu, dtype=complex).ravel()
    mu = mu[np.isfinite(mu) & (np.abs(mu) > min_abs)]
    return np.log(mu) / dt


def sci(x, digits=3):
    """Format a number as $a \\times 10^{b}$ with the given significant digits."""
    if not np.isfinite(x):
        return "--"
    mant, exp = f"{x:.{digits - 1}e}".split("e")
    return rf"${mant} \times 10^{{{int(exp)}}}$"


# ------------------------------------------------------------------
# Main text: analytical and DMD modes
# ------------------------------------------------------------------
def fig_modes():
    phi_pde = load_csv(os.path.join("Graphs_Mode", "Phi_PDE.csv"))
    phi_dmd = load_csv(os.path.join("Graphs_Mode", "Phi_DMD.csv")).real
    n_modes = min(N_MODES_PLOT, phi_pde.shape[1], phi_dmd.shape[1])

    fig, axes = plt.subplots(2, 5, figsize=(ps.FIG_WIDTH, 3.0),
                             sharex=True, sharey=True)
    for i, ax in enumerate(axes.flat):
        if i >= n_modes:
            ax.axis("off")
            continue
        a = phi_pde[:, i] / np.max(np.abs(phi_pde[:, i]))
        d = phi_dmd[:, i] / np.max(np.abs(phi_dmd[:, i]))
        if np.dot(a, d) < 0:
            d = -d
        ax.plot(XI, a, color="black", lw=1.8, label="Analytical")
        ax.plot(XI, d, **ps.line_kw("DMD"))
        ax.set_title(rf"$\chi_{{{i + 1}}}$", pad=6)
        ax.set_xlim(0, 1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_xticks([0, 0.5, 1])
    ps.shared_labels(fig, r"$\xi$", "Amplitude")
    fig.tight_layout(h_pad=1.0, w_pad=0.5)
    ps.figure_legend(fig, axes[:1, :1], ncol=2, below=True)
    ps.save(fig, OUT, "pfr_modes")


# ------------------------------------------------------------------
# Main text: decay rates of DMD vs analytical, plus table
# ------------------------------------------------------------------
def fig_decay_rates():
    # All r DMD eigenvalues (from A_Matrix.csv) and as many analytical decay rates
    _, pe, da = fd_operator()
    lam_dmd = np.sort(decay_rate(dmd_eigs_all()))
    lam_pde = np.sort(analytical_decay_rates(pe, da, len(lam_dmd)))

    # Pair by order (Footnote 4)
    matched = lam_dmd[:len(lam_pde)]
    rel_err = np.abs(matched - lam_pde) / lam_pde
    index = np.arange(len(lam_pde)) + 1

    # Values behind Figure 2 and the agreement stated in Section 3.4
    os.makedirs(OUT, exist_ok=True)
    np.savetxt(os.path.join(OUT, "pfr_decay_rates.csv"),
               np.column_stack([index, lam_pde, matched, rel_err]),
               delimiter=",", header="n,lambda_analytical,lambda_DMD,rel_error",
               comments="")
    print("\nDecay rates (analytical, DMD, relative error):")
    for n, lp, ld, e in zip(index, lam_pde, matched, rel_err):
        print(f"  n={n:2d}  {lp:12.5g}  {ld:12.5g}  {e:9.2e}")
    for tol in MATCH_TOL:
        # number of leading eigenvalues that all agree within the tolerance
        bad = np.where(~(rel_err < tol))[0]
        n_lead = bad[0] if len(bad) else len(rel_err)
        print(f"  leading eigenvalues within {tol:.0%}: {n_lead}")

    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.scatter(index, lam_pde, **ps.scatter_kw("Analytical", size=30))
    ax.scatter(index, matched, **ps.scatter_kw("DMD", size=30))
    ax.set_yscale("log")
    ax.set_xlabel(r"Mode index $m$")
    ax.set_ylabel(r"$|\ln(\mu_m)|/\Delta\tau$")
    ps.figure_legend(fig, [ax], ncol=2)
    fig.tight_layout()
    ps.save(fig, OUT, "pfr_decay_rates")



# ------------------------------------------------------------------
# Supporting Information: analytical vs finite-difference model vs DMD
# ------------------------------------------------------------------
def fd_operator():
    """
    Linear operator A_h of the finite-difference scheme in pfr_model.py for the
    deviation from steady state. The state is the interior nodes; the
    boundary nodes are eliminated with the discretized Danckwerts
    conditions, delta_0 = delta_1/(1 + Pe h) and delta_n = delta_{n-1}.
    One time step of the scheme is delta^{k+1} = (I + dtau A_h) delta^k.
    """
    _, da, pe = model_parameters()
    h = 1.0 / (N_GRID - 1)
    m = N_GRID - 2
    a = np.zeros((m, m))
    c_w = 1 / (pe * h**2) + 1 / h            # coefficient of c_{i-1}
    c_c = -2 / (pe * h**2) - 1 / h - da      # coefficient of c_i
    c_e = 1 / (pe * h**2)                    # coefficient of c_{i+1}
    for r in range(m):
        i = r + 1
        a[r, r] += c_c
        for j, c in ((i - 1, c_w), (i + 1, c_e)):
            if j == 0:
                a[r, 0] += c / (1 + pe * h)
            elif j == N_GRID - 1:
                a[r, m - 1] += c
            else:
                a[r, j - 1] += c
    return a, pe, da


def analytical_decay_rates(pe, da, n_max):
    """lambda_n = Da + Pe/4 + k_n^2/Pe from all positive roots, including k_1."""
    f = lambda x: np.sin(x) * (4 * x**2 - pe**2) - 4 * pe * x * np.cos(x)
    grid = np.linspace(1e-4, (n_max + 2) * np.pi, 200 * (n_max + 2))
    vals = f(grid)
    roots = [brentq(f, grid[i], grid[i + 1])
             for i in range(len(grid) - 1) if vals[i] * vals[i + 1] < 0]
    return da + pe / 4 + np.array(roots[:n_max])**2 / pe


def fig_eig_errors(n_show=None):
    a, pe, da = fd_operator()
    if n_show is None:
        n_show = len(dmd_eigs_all())
    sig = np.linalg.eigvals(a)
    # fully discrete: one explicit Euler step multiplies each mode by 1 + dtau*sigma
    lam_fd = np.sort(-np.log(np.abs(1 + DTAU * sig)) / DTAU)
    lam_an = analytical_decay_rates(pe, da, n_show)
    lam_fd = lam_fd[:n_show]

    lam_dmd = pair_dmd_with_modes(decay_rate(dmd_eigs_all()), n_show)

    err_fd = np.abs(lam_fd - lam_an) / lam_an
    err_dmd = np.abs(lam_dmd - lam_fd) / lam_fd
    n = np.arange(1, n_show + 1)

    os.makedirs(OUT, exist_ok=True)
    np.savetxt(os.path.join(OUT, "pfr_eig_errors.csv"),
               np.column_stack([n, lam_an, lam_fd, lam_dmd, err_fd, err_dmd]),
               delimiter=",", comments="",
               header="n,lambda_analytical,lambda_FD,lambda_DMD,"
                      "rel_err_FD_vs_analytical,rel_err_DMD_vs_FD")
    print("\nDiscretization check (analytical, finite-difference model, DMD):")
    print("   n  analytical      FD model         DMD   FD vs an.  DMD vs FD")
    for nn, la, lf, ld, ef, ed in zip(n, lam_an, lam_fd, lam_dmd, err_fd, err_dmd):
        print(f"  {nn:2d} {la:11.5g} {lf:13.5g} {ld:11.5g}   {ef:8.2e}   {ed:8.2e}")
    for tol in MATCH_TOL:
        ok = np.where(err_dmd < tol)[0]
        print(f"  DMD vs FD model within {tol:.0%}: modes {ok + 1}")

    # Relative errors against the mode index (Figure S1)
    err_dmd_an = np.abs(lam_dmd - lam_an) / lam_an
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.semilogy(n, err_fd, "s-", color="0.5", mfc="none", ms=5, lw=1.0,
                label="Discretized model vs analytical")
    ax.semilogy(n, err_dmd, "x-", color=ps.METHODS["DMD"]["color"], ms=5, lw=1.0,
                label="DMD vs discretized model")
    ax.semilogy(n, err_dmd_an, "o--", color="black", mfc="none", ms=4, lw=0.8,
                label="DMD vs analytical")
    ax.set_xlabel(r"Mode index $m$")
    ax.set_ylabel("Relative error")
    fig.tight_layout()
    ps.figure_legend(fig, [ax], ncol=1)
    ps.save(fig, OUT, "pfr_eig_errors")

# ------------------------------------------------------------------
# Main text: one-step predictions, (a) regular, (b) pruned
# ------------------------------------------------------------------
def fig_prediction():
    """
    One 3 x 3 figure per set of methods, each panel one time:
    pfr_prediction_regular (DMD, POD-EDMD, DFT-EDMD) and
    pfr_prediction_pruned (DMD and the pruned EDMD variants).
    """
    sets = [("pfr_prediction_regular",
             [("DMD", False), ("POD-EDMD", False), ("DFT-EDMD", False)]),
            ("pfr_prediction_pruned",
             [("DMD", False), ("EDMD", True), ("POD-EDMD", True),
              ("DFT-EDMD", True)])]
    key = {("DMD", False): "DMD", ("POD-EDMD", False): "POD_EDMD",
           ("DFT-EDMD", False): "DFT_EDMD", ("EDMD", True): "EDMD_pruned",
           ("POD-EDMD", True): "POD_EDMD_pruned",
           ("DFT-EDMD", True): "DFT_EDMD_pruned"}

    # one-step test predictions at the tolerances chosen by sweep_tolerance.py
    data = np.load(os.path.join("Paper_Data", "pfr_selected.npz"))
    truth = data["truth"]
    for name, methods in sets:
        fig, axes = plt.subplots(3, 3, figsize=(ps.FIG_WIDTH, 5.2),
                                 sharex=True, sharey=True)
        for ax, tau in zip(axes.flat, TAU_PRED):
            k = min(int(round(tau / DTAU)), truth.shape[0] - 1)
            ax.plot(XI, truth[k], **ps.TRUTH)
            for m, pruned in methods:
                ax.plot(XI, data[key[(m, pruned)]][k], **ps.line_kw(m, pruned))
            ax.set_title(rf"$\tau = {tau:g}$", pad=6)
            ax.set_xlim(0, 1)
        ps.shared_labels(fig, r"$\xi$", r"$u(\xi, \tau)$")
        fig.tight_layout(h_pad=1.2)
        ps.figure_legend(fig, axes, both_rows=True)
        ps.save(fig, OUT, name)


# ------------------------------------------------------------------
# Main text: RMSE table with three significant figures
# ------------------------------------------------------------------
def rmse_table():
    """Rows of Table 1, with the tolerances chosen by sweep_tolerance.py."""
    with open(os.path.join("Paper_Data", "pfr_selected.json")) as fh:
        sel = json.load(fh)
    names = [("DMD", "DMD"), ("EDMD (pruned)", "EDMD_pruned"),
             ("POD-EDMD", "POD_EDMD"), ("POD-EDMD (pruned)", "POD_EDMD_pruned"),
             ("DFT-EDMD", "DFT_EDMD"), ("DFT-EDMD (pruned)", "DFT_EDMD_pruned")]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "pfr_rmse_table.tex"), "w") as fh:
        # rows only: Method & Dictionary functions & Tolerance & Rank & RMSE
        for label, key in names:
            d = sel[key]
            nf = f"{d['functions']:,}".replace(",", "{,}")
            fh.write(rf"{label} & {nf} & {sci(d['eps'], 2)} & {d['rank']} & {sci(d['rmse_test'])} \\" + "\n")
    print("\nTable 1 (tolerances chosen on the validation trajectory):")
    print(f"  {'Method':22s} {'Functions':>9s} {'eps':>8s} {'Rank':>5s}  RMSE")
    for label, key in names:
        d = sel[key]
        print(f"  {label:22s} {d['functions']:9d} {d['eps']:8.1e} {d['rank']:5d}  {d['rmse_test']:.3e}")


def fig_training():
    x = load_snapshots("C_data")
    # C_data holds the snapshot pairs trajectory by trajectory, each without
    # its last snapshot: columns q*(steps-1) ... (q+1)*(steps-1)-1
    steps = x.shape[1] // N_TRIALS + 1
    traj = x[:, :(steps - 1) * N_TRIALS].reshape(N_GRID, N_TRIALS, steps - 1)
    _, da, pe = model_parameters()
    cs = discrete_steady_state(da, pe)      # the snapshots are deviations from it

    fig, axes = plt.subplots(3, 3, figsize=(ps.FIG_WIDTH, 5.0),
                             sharex=True, sharey=True)
    for ax, tau in zip(axes.flat, TAU_TRAIN):
        k = min(int(round(tau / DTAU)), steps - 2)
        for q in range(N_TRIALS):
            ax.plot(XI, traj[:, q, k] + cs, lw=0.8, alpha=0.7)
        ax.set_title(rf"$\tau = {tau:g}$", pad=6)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    ps.shared_labels(fig, r"$\xi$", r"$c_A(\xi, \tau)$")
    fig.tight_layout(h_pad=1.2)
    ps.save(fig, OUT, "pfr_training")


# ------------------------------------------------------------------
# Supporting Information: DFT energy spectrum
# ------------------------------------------------------------------
def fig_dft_energy():
    x = load_snapshots("C_data")
    n = x.shape[0]
    energy = np.zeros(n)
    chunk = 20000
    for s in range(0, x.shape[1], chunk):              # chunked to limit memory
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
    ps.save(fig, OUT, "pfr_dft_energy")


# ------------------------------------------------------------------
# Supporting Information: discrete-time eigenvalues with zoom near 1
# ------------------------------------------------------------------
def _eig_sets():
    """Analytical eigenvalues and those of all methods at their chosen tolerances."""
    _, pe, da = fd_operator()
    data = np.load(os.path.join("Paper_Data", "pfr_selected.npz"))
    keys = {("DMD", False): "DMD", ("POD-EDMD", False): "POD_EDMD",
            ("DFT-EDMD", False): "DFT_EDMD", ("EDMD", True): "EDMD_pruned",
            ("POD-EDMD", True): "POD_EDMD_pruned",
            ("DFT-EDMD", True): "DFT_EDMD_pruned"}
    sets = {k: data["eig_" + name] for k, name in keys.items()}
    # as many analytical eigenvalues as DMD eigenvalues
    lam_an = analytical_decay_rates(pe, da, len(sets[("DMD", False)]))
    sets[("Analytical", False)] = np.exp(-lam_an * DTAU)
    return sets


def fig_eigs_discrete(zoom=(0.92, 1.005, -0.04, 0.04)):
    sets = _eig_sets()
    groups = [
        ("(a)", [("Analytical", False), ("DMD", False), ("POD-EDMD", False),
                 ("DFT-EDMD", False)]),
        ("(b)", [("Analytical", False), ("EDMD", True), ("POD-EDMD", True),
                 ("DFT-EDMD", True)]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(ps.FIG_WIDTH, 3.4))
    th = np.linspace(0, 2 * np.pi, 400)
    for ax, (tag, keys) in zip(axes, groups):
        axin = ax.inset_axes([0.60, 0.60, 0.37, 0.37])
        for a in (ax, axin):
            a.plot(np.cos(th), np.sin(th), "k--", lw=0.8)
        # Draw the large sets first so the analytical points stay on top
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
    ps.save(fig, OUT, "pfr_eigs_discrete")


# ------------------------------------------------------------------
# Supporting Information: continuous-time eigenvalues
# ------------------------------------------------------------------
def fig_eigs_continuous():
    sets = _eig_sets()
    groups = [
        ("(a)", [("Analytical", False), ("DMD", False), ("POD-EDMD", False),
                 ("DFT-EDMD", False)]),
        ("(b)", [("Analytical", False), ("EDMD", True), ("POD-EDMD", True),
                 ("DFT-EDMD", True)]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(ps.FIG_WIDTH, 3.2), sharey=True)
    for ax, (tag, keys) in zip(axes, groups):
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
        ax.set_xlabel(r"$\mathrm{Re}(\ln \mu)/\Delta\tau$")
        ax.set_title(tag, loc="left", fontweight="bold", pad=4)
    axes[0].set_ylabel(r"$\mathrm{Im}(\ln \mu)/\Delta\tau$")
    fig.tight_layout()
    ps.figure_legend(fig, axes, ncol=4)
    ps.save(fig, OUT, "pfr_eigs_continuous")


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
        "modes": fig_modes,
        "decay_rates": fig_decay_rates,
        "eig_errors": fig_eig_errors,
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
