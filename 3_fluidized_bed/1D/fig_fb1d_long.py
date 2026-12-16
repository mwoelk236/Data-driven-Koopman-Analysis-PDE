"""
Figure S14: long run of the one-dimensional bed (long_run_1d.py), in the style
of the training figure. (a) space-time plot over 200 s, (b) profiles at
selected times.

    python fig_fb1d_long.py

Saves Figures_FB1D/fb1d_long.png and prints the number of waves at the
profile times.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
import plot_style as ps  # noqa: E402
from long_run_1d import SEED, OUT_DIR, n_waves  # noqa: E402

ps.set_style()
ps.FORMATS = ("png",)

T_PROFILES = [20, 70, 145, 200]    # profiles in panel (b) [s]
HEIGHT = 4.0                       # figure height [in], as the training figure
OUT = "Figures_FB1D"


def panel_tag(ax, tag):
    ax.set_title(tag, loc="left", fontweight="bold", pad=6)


d = np.load(os.path.join(OUT_DIR, f"fb1d_seed{SEED}.npz"))
t, y, phi = d["t"], d["x"], d["phi"]
L = len(y) * (y[1] - y[0])
dt = t[1] - t[0]
times = [s for s in T_PROFILES if s <= t[-1] + 1e-9]

fig = plt.figure(figsize=(ps.FIG_WIDTH, HEIGHT), constrained_layout=True)
top, bottom = fig.subfigures(2, 1, height_ratios=[1.15, 1.0], hspace=0.06)

ax = top.subplots()
step = max(1, len(t) // 4000)              # at most 4000 time columns
im = ax.imshow(phi[::step].T, origin="lower", aspect="auto", cmap="viridis",
               extent=[t[0], t[-1], 0, L], interpolation="nearest")
top.colorbar(im, ax=ax, pad=0.015).set_label(r"$\phi$")
ax.set_xlabel(r"$t$ (s)")
ax.set_ylabel(r"$y$ (cm)")
panel_tag(ax, "(a)")

axes = np.atleast_1d(bottom.subplots(1, len(times), sharey=True))
print("  t (s)   waves")
for a_, s in zip(axes, times):
    k = min(int(round(s / dt)), len(t) - 1)
    a_.plot(y, phi[k], color="tab:blue", lw=0.8)
    a_.set_xlim(0, L)
    a_.set_title(rf"$t = {s:g}$ s", pad=6)
    print(f"  {s:6g}   {n_waves(phi[k]):5d}")
panel_tag(axes[0], "(b)")
bottom.supxlabel(r"$y$ (cm)", fontsize=plt.rcParams["axes.labelsize"])
bottom.supylabel(r"$\phi$", fontsize=plt.rcParams["axes.labelsize"])
ps.save(fig, OUT, "fb1d_long")
