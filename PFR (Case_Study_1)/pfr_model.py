"""
Model, analytical solution, and finite-difference scheme of the tubular
reactor (Case Study 1), shared by sim.py and trajectories.py.
"""

import numpy as np
from scipy.optimize import fsolve
from scipy.integrate import trapezoid

# ------------------------------------------------------------------
# Model parameters
# ------------------------------------------------------------------
L = 1.0          # reactor length [m]
K0 = 1.0e6       # pre-exponential factor [1/s]
EA = 4.71e4      # activation energy [J/mol]
RGAS = 8.314     # gas constant [J/(mol K)]
T = 340.0        # reactor temperature [K]
V = 0.02         # axial velocity [m/s]
DAX = 2e-2       # axial dispersion coefficient [m^2/s]
C_IN = 1.0       # dimensionless inlet concentration

# ------------------------------------------------------------------
# Discretization
# ------------------------------------------------------------------
N_GRID = 201                     # grid points
DXI = 1.0 / (N_GRID - 1)         # grid spacing (dimensionless)
DTAU = 1e-5                      # time step = sampling interval (dimensionless)
TAU_MAX = 0.25                   # simulated time (dimensionless)
TIME_STEPS = int(round(TAU_MAX / DTAU))
XI = np.linspace(0.0, 1.0, N_GRID)

N_IC = 11                        # analytical modes in the initial conditions


def model_parameters():
    """Rate constant, Damkoehler number, and Peclet number."""
    k = K0 * np.exp(-EA / (RGAS * T))
    da = L / V * k
    pe = V * L / DAX
    return k, da, pe


# ------------------------------------------------------------------
# Analytical solution
# ------------------------------------------------------------------
def eigen_value_finder(n_modes, pe):
    """Positive roots kappa_1 < kappa_2 < ... of the characteristic equation (25)."""
    def char_eq(x):
        return np.tan(x) - (pe * 4 * x) / (4 * x**2 - pe**2)
    kn = []
    for m in range(1, n_modes + 1):
        guess = (m - 1) * np.pi + np.pi / 4
        kn.append(fsolve(char_eq, guess)[0])
    return np.array(kn)


def theta_modes(kn, pe, n_modes):
    """Eigenfunctions Theta_m of (24), normalized in L2(0, 1)."""
    theta = np.zeros((N_GRID, n_modes))
    for m in range(n_modes):
        theta[:, m] = np.cos(kn[m] * XI) + (pe / (2 * kn[m])) * np.sin(kn[m] * XI)
        theta[:, m] /= np.sqrt(trapezoid(theta[:, m]**2, XI))
    return theta


def chi_modes(theta, pe):
    """Analytical modes chi_m = exp(Pe xi / 2) Theta_m of (26)."""
    return np.exp(pe * XI / 2)[:, None] * theta


def steady_state_solution(da, pe):
    """Analytical steady state (20)."""
    delta = np.sqrt(pe**2 + 4 * da * pe)
    r1 = pe / 2 + delta / 2
    r2 = pe / 2 - delta / 2
    beta = (r1 / r2) * np.exp(r1 - r2)
    a = C_IN / ((1 - beta) - (r1 - beta * r2) / pe)
    return a * np.exp(r1 * XI) - a * beta * np.exp(r2 * XI)


def build_initial_condition(chi, n_modes, c_ss):
    """Initial condition (31), rescaled to [0, 1]."""
    a = np.random.normal(0.0, 1.0 / np.arange(1, n_modes + 1))
    c0 = chi[:, :n_modes] @ a + c_ss
    return (c0 - np.min(c0)) / (np.max(c0) - np.min(c0))


# ------------------------------------------------------------------
# Finite-difference scheme (Section S1.1)
# ------------------------------------------------------------------
def discrete_steady_state(da, pe):
    """
    Steady state of the finite-difference scheme, including the discretized
    Danckwerts conditions. The deviations from this profile decay to zero.
    """
    h = DXI
    m = np.zeros((N_GRID, N_GRID))
    b = np.zeros(N_GRID)
    # inlet: c_0 (1 + Pe h) - c_1 = Pe h C_in
    m[0, 0], m[0, 1], b[0] = 1.0 + pe * h, -1.0, pe * h * C_IN
    # interior: (1/Pe)(c_{i+1} - 2c_i + c_{i-1})/h^2 - (c_i - c_{i-1})/h - Da c_i = 0
    for i in range(1, N_GRID - 1):
        m[i, i - 1] = 1.0 / (pe * h**2) + 1.0 / h
        m[i, i] = -2.0 / (pe * h**2) - 1.0 / h - da
        m[i, i + 1] = 1.0 / (pe * h**2)
    # outlet: c_{n-1} - c_{n-2} = 0
    m[-1, -1], m[-1, -2] = 1.0, -1.0
    return np.linalg.solve(m, b)


def simulate(c0, da, pe):
    """
    Explicit Euler with upwind convection and central dispersion (S1), with the
    boundary nodes set by (S2) and the zero-gradient outlet condition.
    Returns the profiles at all time steps, shape (TIME_STEPS, N_GRID).
    """
    c = np.zeros((N_GRID, TIME_STEPS))
    c[:, 0] = c0
    for k in range(TIME_STEPS - 1):
        c[-1, k] = c[-2, k]
        c[0, k] = (c[1, k] + pe * DXI * C_IN) / (1.0 + pe * DXI)

        ck = c[:, k]
        dc = (ck[1:-1] - ck[:-2]) / DXI
        d2c = (ck[2:] - 2.0 * ck[1:-1] + ck[:-2]) / DXI**2
        rhs = (1.0 / pe) * d2c - dc - da * ck[1:-1]
        c[1:-1, k + 1] = rhs * DTAU + ck[1:-1]

        c[-1, k + 1] = c[-2, k + 1]
        c[0, k + 1] = (c[1, k + 1] + pe * DXI * C_IN) / (1.0 + pe * DXI)
    return c.T
