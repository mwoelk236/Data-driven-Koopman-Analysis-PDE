"""
Model, initial conditions, and finite-difference scheme of the viscous
Burgers' equation (Case Study 2), shared by sim.py and trajectories.py.
"""

import numpy as np

# ------------------------------------------------------------------
# Model and discretization
# ------------------------------------------------------------------
NU = 0.2                         # viscosity
L = 2.0                          # domain length (periodic)
THETA0 = 5.0                     # mean of the Cole-Hopf variable theta
N_IC = 5                         # Fourier modes of theta in the initial conditions

N_GRID = 101                     # grid points
DX = L / N_GRID                  # periodic grid, x = L coincides with x = 0
X = np.linspace(0.0, L, N_GRID, endpoint=False)
DT = 1e-4                        # time step = sampling interval
T_MAX = 0.8                      # simulated time
TIME_STEPS = int(round(T_MAX / DT))


# ------------------------------------------------------------------
# Initial conditions through the Cole-Hopf transformation (43)
# ------------------------------------------------------------------
def fourier_bases():
    """
    Fourier modes cos(k_n x), sin(k_n x), n = 1..N_IC, as columns (cos, sin,
    cos, sin, ...), and their x derivatives. On this grid the modes have unit
    norm up to rounding, so the normalization leaves them unchanged.
    """
    kn = 2 * np.pi * np.arange(1, N_IC + 1) / L
    basis = np.zeros((N_GRID, 2 * N_IC))
    deriv = np.zeros((N_GRID, 2 * N_IC))
    for n in range(N_IC):
        basis[:, 2 * n] = np.cos(kn[n] * X)
        basis[:, 2 * n + 1] = np.sin(kn[n] * X)
        deriv[:, 2 * n] = -kn[n] * np.sin(kn[n] * X)
        deriv[:, 2 * n + 1] = kn[n] * np.cos(kn[n] * X)
    for j in range(2 * N_IC):
        basis[:, j] /= np.sqrt(np.sum(basis[:, j]**2) * (X[1] - X[0]))
    return basis, deriv


def build_initial_condition(basis, deriv):
    """u(x, 0) = -2 nu theta_x / theta with coefficients ~ N(0, n^-2)."""
    std = 1.0 / np.arange(1, N_IC + 1)
    a = np.random.normal(0.0, std)            # cosine coefficients
    b = np.random.normal(0.0, std)            # sine coefficients
    c = np.zeros(2 * N_IC)
    c[0::2], c[1::2] = a, b
    theta = THETA0 + basis @ c
    theta_x = deriv @ c
    return -2 * NU * theta_x / theta


# ------------------------------------------------------------------
# Finite-difference scheme (S3)
# ------------------------------------------------------------------
def simulate(u0):
    """
    Explicit Euler with central differences for the convective and diffusive
    terms on the periodic grid. Returns the profiles at all time steps,
    shape (TIME_STEPS, N_GRID).
    """
    u = np.zeros((N_GRID, TIME_STEPS))
    u[:, 0] = u0
    for k in range(TIME_STEPS - 1):
        uk = u[:, k]
        up, um = np.roll(uk, -1), np.roll(uk, 1)        # u_{i+1}, u_{i-1}
        d2u = (up - 2 * uk + um) / DX**2
        du = (up - um) / (2 * DX)
        u[:, k + 1] = uk + DT * (NU * d2u - uk * du)
    return u.T
