"""
Figures and tables for Case Study 3, two-dimensional fluidized bed.

Run after fb2d_collect.py, fb2d_dmd.py, and sweep_tolerance_fb2d.py. Nothing
is simulated here; all data are read from Data_FB2D/, Test_Trial/, and
Paper_Data/. All figures are saved as PNG in Figures_FB2D/.

Reference for the spectrum (Section 5.2). For a wave that travels with the
velocity (c_x, c_y), each Fourier mode with indices (n_x, n_y) is a Koopman mode
with the eigenvalue mu = exp(-i 2 pi (n_x c_x / Lx + n_y c_y / Ly) dt). The
velocity is measured from the data by fb2d_dmd.py.

Main text   Figure 8   fb2d_training          one training trajectory, solids fraction at several times
            Figure 12  fb2d_dmd_frequencies   frequency and magnitude of the DMD eigenvalues against
                                              the vertical Fourier index of their modes, with the reference
            Figure 13  fb2d_modes             leading DMD modes
            Figure 14  fb2d_prediction        true field and one-step prediction errors on the test trajectory
            Table 5    fb2d_rmse_table.tex    rows of the RMSE table
Supporting  Figure S19 fb2d_dft_energy        energy of the 2D DFT coefficients with the retained ones
            Figure S20 fb2d_eps_sweep         validation RMSE and rank against the tolerance
            Figure S21 fb2d_eigs_discrete     eigenvalues in the complex plane, one panel per method
            Figure S22 fb2d_eigs_continuous   continuous-time eigenvalues, one panel per method
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
import plot_style as ps  # noqa: E402

np.seterr(divide="ignore", over="ignore", invalid="ignore")

ps.set_style()
ps.FORMATS = ("png",)

# ------------------------------------------------------------------
# Settings (must match sim_2d.py and fb2d_collect.py)
# ------------------------------------------------------------------
OUT = "Figures_FB2D"
CASE = "fb2d"
DT = 0.01                  # sampling interval [s]
PHI0 = 0.57                # snapshots are phi - PHI0
TRAIN_SEED = 1             # trajectory shown in the training figure
# Times in the training figure [s]: the formation of the bubble (about 4 to 7 s in
# seed 1) and the developed bubble. "auto" uses the times relative to the first
# snapshot with phi < PHI_BUBBLE, as for the prediction figure.
T_FIELDS = "auto"
T_FIELDS_REL = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]    # relative to the bubble onset [s]
TRAIN_NCOL = 4             # training figure: panels per row (t = 0, six times, t = 20 s: 2 x 4)
# Times in the prediction figure [s], "auto" as above, on the test trajectory
T_PRED = "auto"
T_PRED_REL = [-0.5, 0.0, 0.5, 1.5]                     # relative to the bubble onset [s]
PHI_BUBBLE = 0.4           # a bubble is present once phi < PHI_BUBBLE somewhere
SHARED_ERROR_SCALE = True  # prediction figure: one color scale and color bar for all errors
N_MODES_SHOWN = 6          # DMD modes in the modes figure
MODES_MOVING = True        # modes figure: only modes with vertical structure (n_y != 0),
                           # one per vertical index n_y; the modes with n_y = 0 are the
                           # stationary horizontal profile (position of the bubble column)
DFT_DECADES = 10           # DFT energy map: color scale over this many decades below the maximum
PRED_METHODS = [("DMD", False), ("EDMD", True), ("POD-EDMD", True), ("DFT-EDMD", True)]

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


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def paper(name):
    return os.path.join("Paper_Data", name)


def wave_speed():
    with open(paper(f"{CASE}_wave_speed.json")) as f:
        return json.load(f)


def grid():
    d = np.load(paper(f"{CASE}_test.npz"))
    x, y = d["x"], d["y"]
    return x, y, len(x) * (x[1] - x[0]), len(y) * (y[1] - y[0])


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


def bubble_onset(phi_traj, offset=0.0):
    """Time of the first snapshot with phi < PHI_BUBBLE (phi_traj: (steps, ...) of phi)."""
    k = np.where(phi_traj.reshape(phi_traj.shape[0], -1).min(axis=1) + offset < PHI_BUBBLE)[0]
    return None if k.size == 0 else k[0] * DT


def pick_times(setting, rel, onset, t_end, fallback):
    """Times for a figure: the fixed list, or onset + rel plus the last time ("auto")."""
    if setting != "auto":
        return [s for s in setting if s <= t_end + 1e-9]
    if onset is None:
        print("  no bubble in this trajectory, fixed times used")
        return [s for s in fallback if s <= t_end + 1e-9] or [round(t_end, 2)]
    times = [float(round(onset + r, 2)) for r in rel if 0 <= onset + r <= t_end + 1e-9]
    if times[-1] < t_end - 1e-9:
        times.append(float(round(t_end, 2)))
    return times


def field_map(ax, field, Lx, Ly, **kw):
    """Field on the grid (Ny, Nx) with y upward."""
    ax.set_xticks([0, Lx / 2, Lx])
    ax.set_yticks([0, Ly / 2, Ly])
    return ax.imshow(field, origin="lower", extent=[0, Lx, 0, Ly],
                     interpolation="nearest", **kw)


def dominant_index(modes, ny, nx):
    """
    Signed Fourier indices (n_y, n_x) of the largest 2D DFT coefficient of each
    mode (columns), excluding the mean.
    """
    f = np.abs(np.fft.fft2(modes.reshape(ny, nx, -1), axes=(0, 1))).reshape(ny * nx, -1)
    f[0] = 0.0
    k = np.argmax(f, axis=0)
    ky = np.fft.fftfreq(ny, d=1.0 / ny).astype(int)
    kx = np.fft.fftfreq(nx, d=1.0 / nx).astype(int)
    return ky[k // nx], kx[k % nx]


# ------------------------------------------------------------------
# Tolerance sweep (drawn from the CSV of sweep_tolerance_fb2d.py)
# ------------------------------------------------------------------
def fig_eps_sweep():
    path = os.path.join(OUT, f"{CASE}_eps_sweep.csv")
    data = np.genfromtxt(path, delimiter=",", names=True)
    with open(paper(f"{CASE}_selected.json")) as fh:
        sel = json.load(fh)
    eps = data["eps"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ps.FIG_WIDTH, 3.2))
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
# Training data: solids fraction of one trajectory at six times
# ------------------------------------------------------------------
def fig_training():
    d = np.load(os.path.join("Data_FB2D", f"{CASE}_seed{TRAIN_SEED}.npz"))
    t, x, y, phi = d["t"], d["x"], d["y"], d["phi"]
    Lx, Ly = len(x) * (x[1] - x[0]), len(y) * (y[1] - y[0])
    onset = bubble_onset(phi)
    times = sorted(set([0.0] + pick_times(T_FIELDS, T_FIELDS_REL, onset, t[-1], [2, 4, 6, 10, 20])))
    print(f"Training figure (seed {TRAIN_SEED}): bubble onset at t = {onset} s, times {times}")
    ks = [int(round(s / DT)) for s in times]
    lo, hi = min(phi[k].min() for k in ks), max(phi[k].max() for k in ks)

    ncol = TRAIN_NCOL
    nrow = int(np.ceil(len(times) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ps.FIG_WIDTH, 1.55 * nrow + 0.4),
                             sharex=True, sharey=True, constrained_layout=True)
    for ax, s, k in zip(axes.flat, times, ks):
        im = field_map(ax, phi[k], Lx, Ly, cmap="viridis", vmin=lo, vmax=hi)
        ax.set_title(rf"$t = {s:g}$ s", pad=6)
        ax.set_aspect("equal")
    for ax in list(axes.flat)[len(times):]:
        ax.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label(r"$\phi$")
    fig.supxlabel(r"$x$ (cm)", fontsize=plt.rcParams["axes.labelsize"])
    fig.supylabel(r"$y$ (cm)", fontsize=plt.rcParams["axes.labelsize"])
    ps.save(fig, OUT, f"{CASE}_training")


# ------------------------------------------------------------------
# One-step predictions on the test trajectory
# ------------------------------------------------------------------
def fig_prediction():
    """
    True field (first column) and one-step prediction error of each method,
    phi_{k+1|k} - phi_{k+1}, at the times T_PRED (one row per time, labeled on the
    right). One x label and one y label for the whole figure. With
    SHARED_ERROR_SCALE, all error columns share one symmetric color scale and one
    color bar; otherwise each method has its own.
    """
    from matplotlib.ticker import MaxNLocator
    data = np.load(paper(f"{CASE}_selected.npz"))
    x, y, Lx, Ly = grid()
    ny, nx = len(y), len(x)
    truth = data["truth"]
    methods = [k for k in PRED_METHODS if KEYS[k] in data.files]
    onset = bubble_onset(truth, offset=PHI0)
    times = pick_times(T_PRED, T_PRED_REL, onset, (truth.shape[0] - 1) * DT, [4, 10, 20])
    print(f"\nPrediction figure (test trajectory): bubble onset at t = {onset} s, times {times}")
    ks = [min(int(round(s / DT)), truth.shape[0] - 1) for s in times]
    lo, hi = min(truth[k].min() for k in ks) + PHI0, max(truth[k].max() for k in ks) + PHI0
    err = {m: [(data[KEYS[m]][k] - truth[k]).reshape(ny, nx) for k in ks] for m in methods}
    emax = {m: max(np.abs(e).max() for e in err[m]) for m in methods}
    print("\nOne-step prediction errors shown (max |error| over the shown times):")
    for m in methods:
        print(f"  {ps.label(*m):22s} {emax[m]:.3e}")
    if SHARED_ERROR_SCALE:
        emax = {m: max(emax.values()) for m in methods}

    nrow, ncol = len(times), 1 + len(methods)
    fig, axes = plt.subplots(nrow, ncol, figsize=(ps.FIG_WIDTH, 1.4 * nrow + 1.1),
                             sharex=True, sharey=True, constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, k in enumerate(ks):
        im_t = field_map(axes[i, 0], truth[k].reshape(ny, nx) + PHI0, Lx, Ly,
                         cmap="viridis", vmin=lo, vmax=hi)
        for j, m in enumerate(methods, start=1):
            im_e = field_map(axes[i, j], err[m][i], Lx, Ly, cmap="RdBu_r",
                             vmin=-emax[m], vmax=emax[m])
            if not SHARED_ERROR_SCALE and i == nrow - 1:
                cb = fig.colorbar(im_e, ax=axes[:, j], location="bottom", aspect=10)
                cb.locator = MaxNLocator(3, symmetric=True)
                cb.update_ticks()
    for i, s in enumerate(times):                # time of each row, on the right
        ax = axes[i, -1]
        ax.yaxis.set_label_position("right")
        ax.set_ylabel(rf"$t = {s:g}$ s", rotation=270, labelpad=12)
    axes[0, 0].set_title("True", pad=6)
    for j, m in enumerate(methods, start=1):
        axes[0, j].set_title(ps.label(*m).replace(" (pruned)", "\n(pruned)"), pad=6)
    for ax in axes.flat:
        ax.set_aspect("equal")
    # one axis label each: x under the middle column, y beside the middle row
    axes[-1, ncol // 2].set_xlabel(r"$x$ (cm)")
    axes[nrow // 2, 0].set_ylabel(r"$y$ (cm)")
    cb = fig.colorbar(im_t, ax=axes[:, 0], location="bottom", aspect=10)
    cb.set_label(r"$\phi$")
    cb.locator = MaxNLocator(3)
    cb.update_ticks()
    if SHARED_ERROR_SCALE:
        cb = fig.colorbar(im_e, ax=axes[:, 1:], location="bottom", aspect=40, shrink=0.8)
        cb.locator = MaxNLocator(5, symmetric=True)
        cb.update_ticks()
        cb.set_label(r"One-step prediction error $\phi_{k+1|k} - \phi_{k+1}$")
    ps.save(fig, OUT, f"{CASE}_prediction")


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
# DMD eigenvalues against the translation reference
# ------------------------------------------------------------------
def fig_dmd_frequencies():
    d = np.load(paper(f"{CASE}_dmd.npz"))
    mu, modes = d["eigvals"], d["modes"]
    ny, nx = len(d["y"]), len(d["x"])
    ws = wave_speed()
    cy, cx, Lx, Ly = ws["c_y"], ws["c_x"], ws["Lx"], ws["Ly"]
    keep = mu.imag >= 0                          # one eigenvalue of each conjugate pair
    mu, modes = mu[keep], modes[:, keep]
    n_y, n_x = dominant_index(modes, ny, nx)
    omega = np.abs(np.log(mu).imag) / DT         # frequency [rad/s]

    def fold(w):
        """Frequency folded into [0, pi/dt] by the sampling."""
        return np.abs((w + np.pi / DT) % (2 * np.pi / DT) - np.pi / DT)

    ref = fold(2 * np.pi * (n_y * cy / Ly + n_x * cx / Lx))
    n_ref = np.arange(0, np.abs(n_y).max() + 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ps.FIG_WIDTH, 2.8), sharex=True)
    ax1.plot(n_ref, fold(2 * np.pi * n_ref * cy / Ly), "k-", lw=1.0, label="Traveling wave")
    ax1.scatter(np.abs(n_y), omega, **ps.scatter_kw("DMD", size=14))
    ax1.set_ylabel(r"$|\mathrm{Im}(\ln \mu)|/\Delta t$ (rad/s)")
    ax2.axhline(1.0, color="k", lw=1.0)
    ax2.scatter(np.abs(n_y), np.abs(mu), **ps.scatter_kw("DMD", size=14))
    ax2.set_ylabel(r"$|\mu|$")
    panel_tag(ax1, "(a)")
    panel_tag(ax2, "(b)")
    ps.shared_labels(fig, r"Vertical Fourier index $|n|$ of the DMD mode")
    fig.tight_layout()
    ps.figure_legend(fig, [ax1, ax2], ncol=2, grid=False)
    ps.save(fig, OUT, f"{CASE}_dmd_frequencies")

    moving = n_y != 0
    rel = np.abs(omega - ref) / np.maximum(ref, 1e-12)
    print(f"\nDMD eigenvalues against the translation (c_y = {cy:.2f}, c_x = {cx:.2f} cm/s):")
    print(f"  {len(mu)} eigenvalues with Im >= 0, {int(moving.sum())} with n_y != 0; of these, "
          f"frequency within 5% of the reference: {int(np.sum(rel[moving] < 0.05))}, "
          f"within 10%: {int(np.sum(rel[moving] < 0.10))} "
          f"(aliasing beyond |n_y| = {Ly / (2 * abs(cy) * DT):.0f})")
    print(f"  |mu| range: {np.abs(mu).min():.5f} to {np.abs(mu).max():.5f}")


def fig_modes():
    d = np.load(paper(f"{CASE}_dmd.npz"))
    mu, modes = d["eigvals"], d["modes"]
    x, y = d["x"], d["y"]
    ny, nx = len(y), len(x)
    Lx, Ly = nx * (x[1] - x[0]), ny * (y[1] - y[0])
    test = np.load(paper(f"{CASE}_test.npz"))["truth"]
    # amplitudes in the last test snapshot, so the modes of the developed bed are shown
    b = np.linalg.lstsq(modes, test[-1].astype(complex), rcond=None)[0]
    weight = np.abs(b) * np.linalg.norm(modes, axis=0)
    cand = np.where(mu.imag >= 0)[0]
    cand = cand[np.argsort(-weight[cand])]
    cy, cx = dominant_index(modes[:, cand], ny, nx)
    print("\nDMD modes with the largest amplitudes in the last test snapshot:")
    for j, iy, ix in list(zip(cand, cy, cx))[:N_MODES_SHOWN]:
        print(f"  (n_x, n_y) = ({ix:3d}, {iy:3d})  |mu| = {np.abs(mu[j]):.5f}  "
              f"angle = {np.angle(mu[j]):+.4f}")
    if MODES_MOVING:
        picked, seen = [], set()
        for j, iy, ix in zip(cand, cy, cx):
            pair = abs(int(iy))                     # one mode per vertical index
            if iy != 0 and pair not in seen:
                picked.append(j)
                seen.add(pair)
            if len(picked) == N_MODES_SHOWN:
                break
        order = np.array(picked)
    else:
        order = cand[:N_MODES_SHOWN]
    n_y, n_x = dominant_index(modes[:, order], ny, nx)
    order = order[np.lexsort((np.abs(n_x), np.abs(n_y)))]
    ws = wave_speed()
    n_y, n_x = dominant_index(modes[:, order], ny, nx)

    ncol = 3
    nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ps.FIG_WIDTH, 1.95 * nrow + 0.45),
                             sharex=True, sharey=True, constrained_layout=True)
    print("\nModes shown" + (" (n_y != 0, one per vertical index):" if MODES_MOVING else ":"))
    for ax, j, iy, ix in zip(axes.flat, order, n_y, n_x):
        if iy < 0 or (iy == 0 and ix < 0):        # label by the index pair with n_y >= 0
            iy, ix = -iy, -ix
        phi = modes[:, j]
        f = np.fft.fft2(phi.reshape(ny, nx))
        kept = np.sqrt(np.abs(f[iy % ny, ix % nx]) ** 2 + np.abs(f[-iy % ny, -ix % nx]) ** 2) \
            / np.linalg.norm(f)
        # a vertically traveling 2D wave has Koopman modes exp(i 2 pi n_y y / L_y) g(x):
        # one vertical index, any horizontal profile (Section 5.2)
        rows = {iy % ny, -iy % ny}
        kept_y = np.sqrt(sum(np.sum(np.abs(f[r]) ** 2) for r in rows)) / np.linalg.norm(f)
        # phase that makes the mode as real as possible, then scaled to [-1, 1]
        a = (phi * np.exp(-1j * np.angle(np.sum(phi ** 2)) / 2)).real
        a = a / np.max(np.abs(a))
        im = field_map(ax, a.reshape(ny, nx), Lx, Ly, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(rf"$n = {iy}$" if MODES_MOVING else rf"$(l, n) = ({ix}, {iy})$", pad=6)
        ref = 2 * np.pi * iy * ws["c_y"] * DT / Ly
        ax.set_aspect("equal")
        print(f"  (n_x, n_y) = ({ix:3d}, {iy:3d})  |mu| = {np.abs(mu[j]):.5f}  "
              f"angle = {np.angle(mu[j]):+.4f}  norm in this Fourier pair = {100 * kept:.1f}%, "
              f"in vertical index n_y = {iy} (all n_x) = {100 * kept_y:.1f}%, "
              f"translation angle 2 pi n_y c_y dt / L_y = {ref:.4f} "
              f"({100 * (abs(np.angle(mu[j])) - ref) / ref:+.1f}%)")
    for ax in list(axes.flat)[len(order):]:
        ax.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("Mode (real part, scaled)")
    fig.supxlabel(r"$x$ (cm)", fontsize=plt.rcParams["axes.labelsize"])
    fig.supylabel(r"$y$ (cm)", fontsize=plt.rcParams["axes.labelsize"])
    ps.save(fig, OUT, f"{CASE}_modes")


# ------------------------------------------------------------------
# DFT energy spectrum
# ------------------------------------------------------------------
def fig_dft_energy():
    d = np.load(paper(f"{CASE}_dft_energy.npz"))
    energy = d["energy"]                         # (Ny, Nx)
    ny, nx = energy.shape
    used = os.path.join("Test_Trial", "selected_modes_used.npy")   # written by sweep_tolerance_fb2d.py
    sel = np.load(used) if os.path.exists(used) else d["selected"]
    ky = np.fft.fftfreq(ny, d=1.0 / ny).astype(int)
    kx = np.fft.fftfreq(nx, d=1.0 / nx).astype(int)
    e = np.fft.fftshift(energy)
    e[e <= 0] = np.nan
    top = np.log10(np.nanmax(e))
    fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
    im = ax.imshow(np.log10(e), origin="lower", cmap="viridis", vmin=top - DFT_DECADES, vmax=top,
                   extent=[kx.min() - 0.5, kx.max() + 0.5, ky.min() - 0.5, ky.max() + 0.5])
    ax.plot(kx[sel % nx], ky[sel // nx], "s", mfc="none", mec="tab:red", ms=2.6, mew=0.7,
            label="Retained")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(r"$\log_{10}$ mean energy")
    ax.set_xlabel(r"Fourier index $l$")
    ax.set_ylabel(r"Fourier index $n$")
    ax.legend(loc="upper right", frameon=True, fontsize=7)
    ps.save(fig, OUT, f"{CASE}_dft_energy")
    print(f"\nDFT: {len(sel)} retained coefficients, "
          f"{100 * energy.ravel()[sel].sum() / energy.sum():.1f}% of the energy, "
          f"|n_x| <= {np.abs(kx[sel % nx]).max()}, |n_y| <= {np.abs(ky[sel // nx]).max()}")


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
