"""
Stability region of the explicit finite-difference scheme for the viscous
Burgers' equation (Supporting Information).

Scheme: explicit Euler in time, central differences for both the convective
term u du/dx and the diffusive term nu d2u/dx2.

Stability conditions of this scheme (von Neumann analysis of the linearized
convection-diffusion equation with velocity u_max):
    diffusive:   d = nu * dt / dx**2 <= 1/2
    convective:  C**2 <= 2 d,  with C = u_max * dt / dx,
                 equivalently dt <= 2 nu / u_max**2
Note that for central differences the convective condition is C**2 <= 2d,
not C <= 1 (which is the condition for upwind differences).

The figure shows the stable and unstable regions in the (dt, nu) plane, the
boundaries of both conditions, and the time step used for the data.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import plot_style as ps  # noqa: E402
from burgers_model import NU, DX, DT  # noqa: E402

ps.set_style()

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
OUT = "Figures_Burgers"
NU_RANGE = (1e-4, 1.0)      # viscosity range shown (log scale)
DT_RANGE = (1e-6, 1e-1)     # time step range shown (log scale)
CHOSEN = (DT, NU)           # (dt, nu) used for the data


# Largest |u| in the training data (sim.py)
U_MAX = float(np.max(np.abs(np.load(os.path.join("Test_Trial", "U_data.npy")))))
N_GRID_MAP = 600


def stability_map(dt, nu):
    """Boolean maps of the two conditions on a (nu, dt) grid."""
    d = nu * dt / DX**2
    c = U_MAX * dt / DX
    diffusive_ok = d <= 0.5
    convective_ok = c**2 <= 2.0 * d
    return diffusive_ok, convective_ok


def main():
    dt = np.logspace(np.log10(DT_RANGE[0]), np.log10(DT_RANGE[1]), N_GRID_MAP)
    nu = np.logspace(np.log10(NU_RANGE[0]), np.log10(NU_RANGE[1]), N_GRID_MAP)
    DT, NU = np.meshgrid(dt, nu)
    diff_ok, conv_ok = stability_map(DT, NU)
    stable = (diff_ok & conv_ok).astype(float)

    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.pcolormesh(dt, nu, stable, cmap=ListedColormap(["#f4b6b6", "#b6cdf4"]),
                  shading="auto", rasterized=True)

    # boundaries of the two conditions
    ax.plot(dt, 0.5 * DX**2 / dt, "k-", lw=1.2,
            label=r"$\nu \Delta t / \Delta x^2 = 1/2$")
    ax.plot(dt, U_MAX**2 * dt / 2.0, "k--", lw=1.2,
            label=r"$\Delta t = 2\nu / u_{\max}^2$")

    # time step used for the data
    ax.plot(*CHOSEN, marker="*", color="black", ms=11, ls="none",
            label="Simulation")

    # region labels
    # placed inside the respective regions (data coordinates, adjust if the
    # parameter ranges change)
    ax.text(1e-5, 2e-2, "Stable", ha="center", va="center")
    ax.text(1e-2, 0.3, "Unstable", ha="center", va="center")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*DT_RANGE)
    ax.set_ylim(*NU_RANGE)
    ax.set_xlabel(r"Time step $\Delta t$")
    ax.set_ylabel(r"Viscosity $\nu$")
    fig.tight_layout()
    ps.figure_legend(fig, [ax], ncol=1)
    ps.save(fig, OUT, "burgers_stability")

    # report the numbers for the chosen point
    dt0, nu0 = CHOSEN
    d0 = nu0 * dt0 / DX**2
    c0 = U_MAX * dt0 / DX
    print(f"Chosen point: dt = {dt0}, nu = {nu0}, u_max = {U_MAX:.3f}")
    print(f"  diffusion number  d = {d0:.3f}  (limit 0.5)")
    print(f"  Courant number    C = {c0:.3f},  C^2 = {c0**2:.1e}  (limit 2d = {2*d0:.2f})")


if __name__ == "__main__":
    main()
