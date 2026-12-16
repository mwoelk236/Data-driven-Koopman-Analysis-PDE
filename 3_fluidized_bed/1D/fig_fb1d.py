"""
Figures and tables for Case Study 3, one-dimensional fluidized bed.

Run after sim_1d.py, fb1d_dmd.py, and sweep_tolerance_fb1d.py. Nothing is
simulated here; all data are read from Data_FB1D/, Test_Trial/, and Paper_Data/.
All figures are saved as PNG in Figures_FB1D/.

Reference for the spectrum. The voidage waves travel upward at nearly the same
speed c, so the profile approximately translates. For a translating profile,
the Fourier modes are Koopman modes with the eigenvalues
mu_n = exp(-i 2 pi n c dt / L) on the unit circle, i.e., the frequency
2 pi n c / L grows linearly with the Fourier index n. c is measured from the
data by fb1d_dmd.py.

Main text   Figure 7   fb1d_training          one training trajectory, space-time plot and profiles
            Figure 9   fb1d_dmd_frequencies   frequency and magnitude of the DMD eigenvalues against
                                              the Fourier index of their modes, with the
                                              traveling-wave reference
            Figure 10  fb1d_modes             leading DMD modes and the Fourier mode of the same index
            Figure 11  fb1d_prediction_pruned one-step predictions (DMD and the pruned variants)
            Table 4    fb1d_rmse_table.tex    rows of the RMSE table
Supporting  Figure S15 fb1d_dft_energy        DFT energy spectrum with the retained modes
            Figure S16 fb1d_eps_sweep         validation RMSE and rank against the tolerance
            Figure S17 fb1d_eigs_discrete     eigenvalues in the complex plane, one panel per method
            Figure S18 fb1d_eigs_continuous   continuous-time eigenvalues, one panel per method
The full POD and DFT dictionaries are too large to be computed, so the figure
with DMD and the full dictionaries (fb1d_prediction_regular) is not made.
Figure S14 (long run) is made by fig_fb1d_long.py.
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
import plot_style as ps  # noqa: E402

np.seterr(divide="ignore", over="ignore", invalid="ignore")   # spurious matmul warnings on macOS

ps.set_style()
ps.FORMATS = ("png",)

# ------------------------------------------------------------------
# Settings (must match sim_1d.py)
# ------------------------------------------------------------------
OUT = "Figures_FB1D"
CASE = "fb1d"
DT = 0.01                  # sampling interval [s]
PHI0 = 0.57                # snapshots are phi - PHI0 (SUBTRACT_MEAN in sim_1d.py)
TRAIN_SEED = 1             # trajectory shown in the training figure
T_PROFILES = [0, 4, 10, 20]                       # profiles in the training figure [s]
TRAIN_HEIGHT = 4.0         # height of the training figure [in]
T_PRED = [0.01, 2, 4, 6, 8, 10, 14, 17, 20]       # times in the prediction figures [s]
Y_WINDOW = (40, 70)        # part of the bed shown in the prediction figures (None: whole bed)
N_MODES_SHOWN = 6          # DMD modes in the modes figure

MAKE = {
    "eps_sweep": True,
    "training": True,
    "prediction": True,
    "rmse_table": True,
    "dmd_frequencies": True,
    "modes": True,
    "dft_energy": True,
    "eigs_discrete": True,
    "eigs_continuous": True,
    "spectra_report": True,
}

KEYS = {("DMD", False): "DMD", ("EDMD", True): "EDMD_pruned",
        ("POD-EDMD", False): "POD_EDMD", ("POD-EDMD", True): "POD_EDMD_pruned",
        ("DFT-EDMD", False): "DFT_EDMD", ("DFT-EDMD", True): "DFT_EDMD_pruned"}

GROUPS = [
    ("(a)", [("DMD", False), ("POD-EDMD", False), ("DFT-EDMD", False)]),
    ("(b)", [("EDMD", True), ("POD-EDMD", True), ("DFT-EDMD", True)]),
]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def paper(name):
    return os.path.join("Paper_Data", name)


def wave_speed():
    with open(paper(f"{CASE}_wave_speed.json")) as f:
        return json.load(f)


def continuous(mu, dt=DT, min_abs=1e-8):
    mu = np.asarray(mu, dtype=complex).ravel()
    mu = mu[np.isfinite(mu) & (np.abs(mu) > min_abs)]
    return np.log(mu) / dt


def sci(x, digits=3):
    if not np.isfinite(x):
        return "--"
    mant, exp = f"{x:.{digits - 1}e}".split("e")
    return rf"${mant} \times 10^{{{int(exp)}}}$"


def panel_tag(ax, tag):
    ax.set_title(tag, loc="left", fontweight="bold", pad=6)


def dominant_index(modes):
    """
    Fourier index n >= 1 with the largest coefficient of each mode (columns).
    DMD modes are complex, and a traveling mode exp(-i k y) has its coefficient
    at a negative frequency, so both halves of the spectrum are searched.
    """
    f = np.abs(np.fft.fft(modes, axis=0))
    n = modes.shape[0]
    idx = 1 + np.argmax(f[1:], axis=0)
    return np.minimum(idx, n - idx)


# ------------------------------------------------------------------
# Tolerance sweep (drawn from the CSV of sweep_tolerance_fb1d.py)
# ------------------------------------------------------------------
def fig_eps_sweep():
    path = os.path.join(OUT, f"{CASE}_eps_sweep.csv")
    data = np.genfromtxt(path, delimiter=",", names=True)
    with open(paper(f"{CASE}_selected.json")) as fh:
        sel = json.load(fh)
    eps = data["eps"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ps.FIG_WIDTH, 3.1))
    for key, name in KEYS.items():
        if f"rmse_val_{name}" not in data.dtype.names:
            continue                              # infeasible method
        st = ps.METHODS[key[0]]
        kw = dict(color=st["color"], marker=st["marker"], ms=3.5, lw=1.0,
                  mfc="none" if key[1] else st["color"], label=ps.label(*key))
        rv, rk = data[f"rmse_val_{name}"], data[f"rank_{name}"]
        ax1.loglog(eps, rv, **kw)
        ax2.semilogx(eps, rk, **kw)
        j = int(np.argmin(np.abs(np.log(eps / sel[name]["eps"]))))
        ax1.plot(eps[j], rv[j], marker="*", color=st["color"], ms=11,
                 mec="black", mew=0.6, ls="none", zorder=5)
    ax1.set_ylabel("One-step RMSE (validation)")
    ax2.set_ylabel("Rank")
    ax2.set_yscale("log")
    panel_tag(ax1, "(a)")
    panel_tag(ax2, "(b)")
    ps.shared_labels(fig, r"Tolerance $\varepsilon$")
    fig.tight_layout()
    ps.figure_legend(fig, [ax1], ncol=2, grid=False)
    ps.save(fig, OUT, f"{CASE}_eps_sweep")


# ------------------------------------------------------------------
# Training data: one trajectory
# ------------------------------------------------------------------
def fig_training():
    d = np.load(os.path.join("Data_FB1D", f"{CASE}_seed{TRAIN_SEED}.npz"))
    t, y, phi = d["t"], d["x"], d["phi"]
    L = len(y) * (y[1] - y[0])
    times = [s for s in T_PROFILES if s <= t[-1] + 1e-9]

    fig = plt.figure(figsize=(ps.FIG_WIDTH, TRAIN_HEIGHT), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.15, 1.0], hspace=0.06)

    ax = top.subplots()
    im = ax.imshow(phi.T, origin="lower", aspect="auto", cmap="viridis",
                   extent=[t[0], t[-1], 0, L], interpolation="nearest")
    cb = top.colorbar(im, ax=ax, pad=0.015)
    cb.set_label(r"$\phi$")
    ax.set_xlabel(r"$t$ (s)")
    ax.set_ylabel(r"$y$ (cm)")
    panel_tag(ax, "(a)")

    axes = bottom.subplots(1, len(times), sharey=True)
    for a_, s in zip(np.atleast_1d(axes), times):
        k = int(round(s / DT))
        a_.plot(y, phi[k], color="tab:blue", lw=0.8)
        a_.set_xlim(0, L)
        a_.set_title(rf"$t = {s:g}$ s", pad=6)
    panel_tag(np.atleast_1d(axes)[0], "(b)")
    bottom.supxlabel(r"$y$ (cm)", fontsize=plt.rcParams["axes.labelsize"])
    bottom.supylabel(r"$\phi$", fontsize=plt.rcParams["axes.labelsize"])
    ps.save(fig, OUT, f"{CASE}_training")


# ------------------------------------------------------------------
# One-step predictions on the test trajectory
# ------------------------------------------------------------------
def fig_prediction():
    data = np.load(paper(f"{CASE}_selected.npz"))
    truth = data["truth"] + PHI0
    x = np.load(paper(f"{CASE}_test.npz"))["x"]
    L = len(x) * (x[1] - x[0])
    sets = [(f"{CASE}_prediction_regular", [("DMD", False), ("POD-EDMD", False), ("DFT-EDMD", False)]),
            (f"{CASE}_prediction_pruned", [("DMD", False), ("EDMD", True), ("POD-EDMD", True),
                                           ("DFT-EDMD", True)])]
    times = [s for s in T_PRED if s <= (truth.shape[0] - 1) * DT + 1e-9]
    for name, methods in sets:
        methods = [k for k in methods if KEYS[k] in data.files]     # skip infeasible methods
        if methods == [("DMD", False)]:
            print(f"  {name}: only DMD available, skipped")
            continue
        fig, axes = plt.subplots(3, 3, figsize=(ps.FIG_WIDTH, 5.2), sharex=True, sharey=True)
        for ax, s in zip(axes.flat, times):
            k = min(int(round(s / DT)), truth.shape[0] - 1)
            ax.plot(x, truth[k], **ps.TRUTH)
            for m, pruned in methods:
                ax.plot(x, data[KEYS[(m, pruned)]][k] + PHI0, **ps.line_kw(m, pruned))
            ax.set_title(rf"$t = {s:g}$ s", pad=6)
            ax.set_xlim(*(Y_WINDOW or (0, L)))
        lo, hi = truth.min(), truth.max()
        pad = 0.1 * (hi - lo)
        axes.flat[0].set_ylim(lo - pad, hi + pad)
        ps.shared_labels(fig, r"$y$ (cm)", r"$\phi(y, t)$")
        fig.tight_layout(h_pad=1.2)
        ps.figure_legend(fig, axes, ncol=len(methods) + 1, grid=False)
        ps.save(fig, OUT, name)


def rmse_table():
    with open(paper(f"{CASE}_selected.json")) as fh:
        sel = json.load(fh)
    names = [("DMD", "DMD"), ("EDMD (pruned)", "EDMD_pruned"),
             ("POD-EDMD", "POD_EDMD"), ("POD-EDMD (pruned)", "POD_EDMD_pruned"),
             ("DFT-EDMD", "DFT_EDMD"), ("DFT-EDMD (pruned)", "DFT_EDMD_pruned")]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{CASE}_rmse_table.tex"), "w") as fh:
        # rows only: Method & Dictionary functions & tolerance & Rank & RMSE
        for label, key in names:
            d = sel[key]
            nf = f"{d['functions']:,}".replace(",", "{,}")
            if d.get("infeasible"):
                fh.write(rf"{label} & {nf} & -- & -- & -- \\" + "\n")
            else:
                fh.write(rf"{label} & {nf} & {sci(d['eps'], 2)} & {d['rank']} & {sci(d['rmse_test'])} \\" + "\n")
    print("\nRMSE table rows (tolerances chosen on the validation trajectory):")
    print(f"  {'Method':22s} {'Functions':>9s} {'eps':>8s} {'Rank':>5s}  {'RMSE':>9s}  |mu|>1")
    for label, key in names:
        d = sel[key]
        if d.get("infeasible"):
            print(f"  {label:22s} {d['functions']:9d}   infeasible (dictionary too large)")
            continue
        print(f"  {label:22s} {d['functions']:9d} {d['eps']:8.1e} {d['rank']:5d}  "
              f"{d['rmse_test']:.3e}  {d.get('eig_outside_unit_circle', '--')}")


# ------------------------------------------------------------------
# DMD eigenvalues against the traveling-wave reference
# ------------------------------------------------------------------
def fig_dmd_frequencies():
    d = np.load(paper(f"{CASE}_dmd.npz"))
    mu, modes = d["eigvals"], d["modes"]
    ws = wave_speed()
    c, L = ws["c"], ws["L"]
    keep = mu.imag >= 0                          # one eigenvalue of each conjugate pair
    mu, modes = mu[keep], modes[:, keep]
    n = dominant_index(modes)
    omega = np.abs(np.log(mu).imag) / DT         # frequency [rad/s]
    n_ref = np.arange(0, n.max() + 2)

    def reference(nn):
        """Traveling-wave frequency 2 pi n c / L, folded into [0, pi/dt] by the sampling."""
        w = 2 * np.pi * nn * c / L
        return np.abs((w + np.pi / DT) % (2 * np.pi / DT) - np.pi / DT)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ps.FIG_WIDTH, 3.1), sharex=True)
    ax1.plot(n_ref, reference(n_ref), "k-", lw=1.0, label="Traveling wave")
    ax1.scatter(n, omega, **ps.scatter_kw("DMD", size=14))
    ax1.set_ylabel(r"$|\mathrm{Im}(\ln \mu)|/\Delta t$ (rad/s)")
    ax2.axhline(1.0, color="k", lw=1.0)
    ax2.scatter(n, np.abs(mu), **ps.scatter_kw("DMD", size=14))
    ax2.set_ylabel(r"$|\mu|$")
    panel_tag(ax1, "(a)")
    panel_tag(ax2, "(b)")
    ps.shared_labels(fig, r"Fourier index $|n|$ of the DMD mode")
    fig.tight_layout()
    ps.figure_legend(fig, [ax1, ax2], ncol=2, grid=False)
    ps.save(fig, OUT, f"{CASE}_dmd_frequencies")

    rel = np.abs(omega - reference(n)) / np.maximum(reference(n), 1e-12)
    print(f"\nDMD eigenvalues against the traveling wave (c = {c:.2f} cm/s):")
    print(f"  {len(mu)} eigenvalues with Im >= 0, frequency within 5% of 2 pi n c / L: "
          f"{int(np.sum(rel < 0.05))}, within 10%: {int(np.sum(rel < 0.10))} "
          f"(aliasing beyond n = {L / (2 * c * DT):.0f})")
    print(f"  |mu| range: {np.abs(mu).min():.5f} to {np.abs(mu).max():.5f}")


def fig_modes():
    d = np.load(paper(f"{CASE}_dmd.npz"))
    mu, modes, x = d["eigvals"], d["modes"], d["x"]
    test = np.load(paper(f"{CASE}_test.npz"))["truth"]
    L = len(x) * (x[1] - x[0])
    # amplitudes in the last test snapshot, so the modes of the developed waves are shown
    b = np.linalg.lstsq(modes, test[-1].astype(complex), rcond=None)[0]
    weight = np.abs(b) * np.linalg.norm(modes, axis=0)
    cand = np.where(mu.imag >= 0)[0]
    order = cand[np.argsort(-weight[cand])][:N_MODES_SHOWN]
    order = order[np.argsort(dominant_index(modes[:, order]))]

    ncol = 3
    nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ps.FIG_WIDTH, 1.9 * nrow), sharex=True, sharey=True)
    print("\nLeading DMD modes (amplitude in the last test snapshot):")
    for ax, j in zip(axes.flat, order):
        phi = modes[:, j]
        nj = int(dominant_index(phi[:, None])[0])
        basis = np.column_stack([np.cos(2 * np.pi * nj * x / L), np.sin(2 * np.pi * nj * x / L)])
        coef = np.linalg.lstsq(basis, phi, rcond=None)[0]
        proj = basis @ coef
        kept = np.linalg.norm(proj) / np.linalg.norm(phi)
        # common phase so that both curves are real
        phase = np.exp(-1j * np.angle(coef[0] - 1j * coef[1]))
        a = (phi * phase).real
        s = np.max(np.abs(a))
        ax.plot(x, (proj * phase).real / s, color="black", lw=1.6, label="Fourier mode")
        ax.plot(x, a / s, **ps.line_kw("DMD"))
        ax.set_title(rf"$n = {nj}$", pad=6)
        ax.set_xlim(0, L)
        print(f"  n = {nj:4d}  |mu| = {np.abs(mu[j]):.5f}  angle = {np.angle(mu[j]):+.4f}  "
              f"norm kept by the Fourier projection = {100 * kept:.1f}%")
    for ax in list(axes.flat)[len(order):]:
        ax.set_visible(False)
    ps.shared_labels(fig, r"$y$ (cm)", "Amplitude")
    fig.tight_layout(h_pad=1.2)
    ps.figure_legend(fig, axes, ncol=2, grid=False)
    ps.save(fig, OUT, f"{CASE}_modes")


# ------------------------------------------------------------------
# DFT energy spectrum
# ------------------------------------------------------------------
def fig_dft_energy():
    d = np.load(paper(f"{CASE}_dft_energy.npz"))
    energy = d["energy"]
    used = os.path.join("Test_Trial", "selected_modes_used.npy")   # written by sweep_tolerance_fb1d.py
    sel = np.load(used) if os.path.exists(used) else d["selected"]
    n = len(energy)
    j = np.arange(n // 2 + 1)
    folded = np.unique(np.minimum(sel, n - sel))
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.semilogy(j[1:], energy[j[1:]], "o-", color="0.4", ms=1.5, lw=0.6, label="All modes")
    ax.semilogy(folded[folded > 0], energy[folded[folded > 0]], "o", color="tab:red",
                ms=3, label="Retained")
    ax.set_xlabel(r"Fourier index $|n|$")
    ax.set_ylabel(r"Mean energy $|\hat{u}_n|^2$")
    fig.tight_layout()
    ps.figure_legend(fig, [ax], ncol=2, grid=False)
    ps.save(fig, OUT, f"{CASE}_dft_energy")
    print(f"\nDFT: {len(sel)} retained coefficients, {100 * energy[sel].sum() / energy.sum():.1f}% "
          f"of the energy, Fourier indices 1 to {folded.max()}")


# ------------------------------------------------------------------
# Spectra of all methods
# ------------------------------------------------------------------
def _eig_sets():
    data = np.load(paper(f"{CASE}_selected.npz"))
    sets = {}
    for key, name in KEYS.items():
        if "eig_" + name in data.files and data["eig_" + name].size:
            sets[key] = data["eig_" + name]
    return sets


def _eig_title(ax, key, i):
    """Panel tag on the left, method name on the right in two lines (narrow panels)."""
    panel_tag(ax, f"({chr(97 + i)})")
    name = ps.label(*key)
    # two lines for every method: the name on the upper line, "(pruned)" or nothing below,
    # so the name never overlaps the tag on the lower line
    name = name.replace(" (pruned)", "\n(pruned)") if "(pruned)" in name else name + "\n "
    ax.set_title(name, loc="right", pad=4, fontsize=8)


def _eig_axes(n, height):
    """One row of panels for the spectra, one per method."""
    fig, axes = plt.subplots(1, n, figsize=(ps.FIG_WIDTH, height), sharex=True, sharey=True,
                             squeeze=False)
    return fig, axes[0]


def fig_eigs_discrete():
    sets = _eig_sets()
    keys = [k for k in KEYS if k in sets]
    n = len(keys)
    # square panels: width per panel of about (6.5 - 0.6) / n inches
    fig, axes = _eig_axes(n, (ps.FIG_WIDTH - 0.6) / n + 0.8)
    th = np.linspace(0, 2 * np.pi, 400)
    lim = max(1.15, 1.05 * max(np.abs(sets[k]).max() for k in keys))
    for i, (ax, key) in enumerate(zip(axes, keys)):
        ax.plot(np.cos(th), np.sin(th), "k--", lw=0.8)
        mu = np.asarray(sets[key], dtype=complex)
        ax.scatter(mu.real, mu.imag, **ps.scatter_kw(*key, size=3))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        _eig_title(ax, key, i)
    ps.shared_labels(fig, r"$\mathrm{Re}(\mu)$", r"$\mathrm{Im}(\mu)$")
    fig.tight_layout(w_pad=0.4)
    ps.save(fig, OUT, f"{CASE}_eigs_discrete")


def fig_eigs_continuous():
    sets = _eig_sets()
    keys = [k for k in KEYS if k in sets]
    n = len(keys)
    fig, axes = _eig_axes(n, 2.4)
    for i, (ax, key) in enumerate(zip(axes, keys)):
        lc = continuous(sets[key])
        ax.scatter(lc.real, lc.imag, **ps.scatter_kw(*key, size=3))
        ax.set_xscale("symlog", linthresh=1e0)
        ax.set_yscale("symlog", linthresh=1e1)
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xticks([-1e2, 0])
        ax.tick_params(axis="x", labelsize=7)
        _eig_title(ax, key, i)
    ps.shared_labels(fig, r"$\mathrm{Re}(\ln \mu)/\Delta t$", r"$\mathrm{Im}(\ln \mu)/\Delta t$")
    fig.tight_layout(w_pad=0.4)
    ps.save(fig, OUT, f"{CASE}_eigs_continuous")


def report_spectra():
    sets = _eig_sets()
    print("\nSpectra at the chosen tolerances:")
    print(f"  {'method':22s} {'eigenvalues':>11s} {'max |mu|':>12s} {'|mu| > 1':>9s}")
    for key, mu in sets.items():
        mu = np.abs(np.asarray(mu))
        print(f"  {ps.label(*key):22s} {len(mu):11d} {mu.max():12.8f} {int(np.sum(mu > 1)):9d}")


if __name__ == "__main__":
    jobs = {
        "eps_sweep": fig_eps_sweep,
        "training": fig_training,
        "prediction": fig_prediction,
        "rmse_table": rmse_table,
        "dmd_frequencies": fig_dmd_frequencies,
        "modes": fig_modes,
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
