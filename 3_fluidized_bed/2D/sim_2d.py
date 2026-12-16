"""
Case Study 3, two-dimensional fluidized bed: one trajectory of the two-fluid
model (Sections 5.1 to 5.3 and S4.1).

    python sim_2d.py <seed>

The paper uses the seeds 1 to 30 (training), 101 (validation), and 201 (test).
One trajectory takes about 2 h, so the trajectories are run as separate jobs
(cluster/submit_fb2d.sh); fb2d_collect.py then forms the snapshot matrices.

Coordinate y points upward, gravity acts in -y, the fluid flows in +y.
Arrays have the shape (Ny, Nx), with the y index first.

Output
  Data_FB2D/fb2d_seed<seed>.npz   phi and v_s,y at the sampling times
"""

import os
import sys
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ============================================================
# 1)  Parameters (Table 3 of the paper, CGS units)
# ============================================================
rho_s  = 2.2; rho_f = 0.0013; mu_f = 1.81e-4
g = 980.0; v_t = 142.0; phi_p = 0.65; phi_0 = 0.57
C1 = 1.08*10.0; r_gks = 0.3; A = 0.5; n_gks = 4.35
phi_max = phi_p - 1e-3                  # bound used only inside the closures

Ly = 10.0;  Lx = 10.0
Ny = 64;    Nx = 64
dy = Ly/Ny; dx = Lx/Nx
div2dx = 1./(2*dx); div2dy = 1./(2*dy)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42

# time step parameters
CFL   = 0.25; T_end = 20.0
save_every = 0.01                       # sampling interval
dt_max = 1e-4; dt_min = 1e-7

# ============================================================
# 2)  Central differences on the periodic grid
# ============================================================
def _dx(f):
    o = np.empty_like(f)
    o[:, 1:-1] = f[:, 2:] - f[:, :-2]
    o[:,  0]   = f[:,  1] - f[:, -1]
    o[:, -1]   = f[:,  0] - f[:, -2]
    return o * div2dx

def _dy(f):
    o = np.empty_like(f)
    o[1:-1, :] = f[2:, :] - f[:-2, :]
    o[ 0,   :] = f[ 1, :] - f[-1,  :]
    o[-1,   :] = f[ 0, :] - f[-2,  :]
    return o * div2dy

# Three-point differences d/dx(mu df/dx) and d/dy(mu df/dy) with face-averaged mu (S20).
# Applying _dx twice couples only points two cells apart and does not damp the
# grid-scale (odd-even) mode, which grew into vertical stripes in the horizontal direction.
def _lapx(mu, f):
    mE = 0.5*(mu + np.roll(mu, -1, axis=1)); mW = 0.5*(mu + np.roll(mu, 1, axis=1))
    return (mE*(np.roll(f, -1, axis=1) - f) - mW*(f - np.roll(f, 1, axis=1))) / dx**2

def _lapy(mu, f):
    mN = 0.5*(mu + np.roll(mu, -1, axis=0)); mS = 0.5*(mu + np.roll(mu, 1, axis=0))
    return (mN*(np.roll(f, -1, axis=0) - f) - mS*(f - np.roll(f, 1, axis=0))) / dy**2

# ============================================================
# 3)  MUSCL flux with the minmod limiter, as in the 1D scheme (S9, S10)
# ============================================================
def muscl_flux(phi, vel, axis):
    dpL = phi - np.roll(phi, 1, axis=axis); dpR = np.roll(phi, -1, axis=axis) - phi
    slope = np.where(dpL*dpR > 0, np.where(np.abs(dpL) < np.abs(dpR), dpL, dpR), 0.0)
    phiR = phi + 0.5*slope
    phiL = np.roll(phi, -1, axis=axis) - 0.5*np.roll(slope, -1, axis=axis)
    vface = 0.5*(vel + np.roll(vel, -1, axis=axis))
    return np.where(vface >= 0, phiR*vface, phiL*vface)

# ============================================================
# 4)  Closures (48), (50)
# ============================================================
def closures(phi):
    phi  = np.clip(phi, 1e-8, phi_max)
    et   = np.exp(r_gks * phi / (phi_p - phi))
    ps   = C1 * phi**3 * et
    dps  = C1 * et * (3*phi**2 + phi**3 * r_gks*phi_p / (phi_p - phi)**2)
    mu_s = A * phi / (1 - (phi/phi_p)**(1.0/3.0))
    beta = (rho_s - rho_f)*g*phi / (v_t*(1 - phi)**(n_gks - 1))
    return ps, dps, mu_s, beta

# ============================================================
# 5)  Variable-coefficient Poisson operator (S23)
# ============================================================
# d/dx(zeta d/dx p) + d/dy(zeta d/dy p) with the central differences _dx, _dy, so that the
# corrected flux satisfies _dx(q_x) + _dy(q_y) = 0 exactly. The operator couples only points
# two cells apart, so it splits into four decoupled (Ny/2 x Nx/2) sub-grids, one per parity of
# the two indices. Each sub-grid is solved by sparse LU in every step, with one point pinned.
Nys, Nxs = Ny//2, Nx//2
_sidx  = np.arange(Nys*Nxs).reshape(Nys, Nxs)
_scols = np.concatenate([_sidx.ravel(),
                         np.roll(_sidx, -1, axis=1).ravel(), np.roll(_sidx, 1, axis=1).ravel(),
                         np.roll(_sidx, -1, axis=0).ravel(), np.roll(_sidx, 1, axis=0).ravel()])
_srows = np.tile(_sidx.ravel(), 5)
_skeep = np.tile(np.arange(Nys*Nxs) != 0, 5)          # drop the row of the pinned point 0
_rows_p = np.concatenate([_srows[_skeep], [0]]); _cols_p = np.concatenate([_scols[_skeep], [0]])
_par   = [(0, 0), (0, 1), (1, 0), (1, 1)]
# CSC pattern computed once; each step only reorders the coefficient values
_M0 = sp.csc_matrix((np.arange(1.0, _rows_p.size + 1.0), (_rows_p, _cols_p)), shape=(Nys*Nxs, Nys*Nxs))
_perm, _ind, _ptr = (_M0.data - 1).astype(int), _M0.indices.copy(), _M0.indptr.copy()

def poisson_factor(zeta):
    zE = np.roll(zeta, -1, axis=1); zW = np.roll(zeta, 1, axis=1)
    zN = np.roll(zeta, -1, axis=0); zS = np.roll(zeta, 1, axis=0)
    cx = 1.0/(4*dx**2); cy = 1.0/(4*dy**2)
    lus = []
    for py, px in _par:
        e, w = zE[py::2, px::2].ravel(), zW[py::2, px::2].ravel()
        nn, s = zN[py::2, px::2].ravel(), zS[py::2, px::2].ravel()
        data = np.concatenate([-(e + w)*cx - (nn + s)*cy, e*cx, w*cx, nn*cy, s*cy])
        data = np.concatenate([data[_skeep], [1.0]])[_perm]
        M = sp.csc_matrix((data, _ind, _ptr), shape=(Nys*Nxs, Nys*Nxs))
        lus.append(spla.splu(M, permc_spec='MMD_AT_PLUS_A'))
    return lus

def poisson_solve(lus, rhs_list):
    out = [np.zeros((Ny, Nx)) for _ in rhs_list]
    for (py, px), lu in zip(_par, lus):
        R = np.column_stack([r[py::2, px::2].ravel() for r in rhs_list]); R[0, :] = 0.0
        P = lu.solve(R)
        for k in range(len(rhs_list)):
            out[k][py::2, px::2] = P[:, k].reshape(Nys, Nxs)
    return out

# ============================================================
# 6)  Uniform state (54)
# ============================================================
dp_0 = (phi_0*rho_s + (1 - phi_0)*rho_f) * g          # hydrostatic pressure gradient
u_0     = phi_0*(rho_s - rho_f)*g / ((rho_s - rho_f)*g*phi_0 / (v_t*(1 - phi_0)**(n_gks - 1)))

# ============================================================
# 7)  Initial condition (58): random Fourier perturbation of phi_0
# ============================================================
y_a = np.linspace(0, Ly, Ny, endpoint=False)
x_a = np.linspace(0, Lx, Nx, endpoint=False)
YY, XX = np.meshgrid(y_a, x_a, indexing='ij')

np.random.seed(seed)
epsilon  = 1e-3         # overall perturbation amplitude
N_modes  = 5            # number of modes in each direction

phi_init = phi_0 * np.ones((Ny, Nx))

for m in range(1, N_modes + 1):             # vertical index
    for n in range(0, N_modes + 1):         # horizontal index, n = 0: purely vertical modes
        std = epsilon / np.sqrt(m**2 + n**2)
        Amn = np.random.normal(0, std)
        Bmn = np.random.normal(0, std)
        Cmn = np.random.normal(0, std)
        Dmn = np.random.normal(0, std)
        phi_init += (
            Amn * np.cos(2*np.pi*m*YY/Ly) * np.cos(2*np.pi*n*XX/Lx) +
            Bmn * np.sin(2*np.pi*m*YY/Ly) * np.sin(2*np.pi*n*XX/Lx) +
            Cmn * np.cos(2*np.pi*m*YY/Ly) * np.sin(2*np.pi*n*XX/Lx) +
            Dmn * np.sin(2*np.pi*m*YY/Ly) * np.cos(2*np.pi*n*XX/Lx)
        )

phi = phi_init.copy()

vx = np.zeros((Ny, Nx));  vy = np.zeros((Ny, Nx))
ux = np.zeros((Ny, Nx));  uy = u_0 * np.ones((Ny, Nx))
q0y = float(np.mean(phi*vy + (1 - phi)*uy))

phi_hist = [phi.copy()]
vy_hist  = [vy.copy()]
t_hist   = [0.0]
qy_hist  = [q0y]

# ============================================================
# 8)  Time loop: fractional-step method (Section S4.1)
# ============================================================
t = 0.0
step = 0
t_wall = time.time()
next_save_t = save_every

phi_mean0 = float(phi.mean()); phi_peak = float(phi.max()); div_res_max = 0.0

while t < T_end - 1e-13:
    ps, dps, mu_s, beta = closures(phi)
    pf = phi; pg = 1.0 - phi

    # time step (S14), shortened to reach each sampling time exactly
    cw  = np.sqrt(np.maximum(dps/rho_s, 1e-6))
    vv  = max(float(np.max(np.abs(vx))), float(np.max(np.abs(vy))),
              float(np.max(np.abs(ux))), float(np.max(np.abs(uy))))
    dt  = float(np.clip(CFL*dx / max(vv, cw.max()), dt_min, dt_max))
    dt  = min(dt, T_end - t)
    if t + dt > next_save_t:
        dt = next_save_t - t

    # First-order derivatives and divergence
    dvx   = _dx(vx);  dvy_y = _dy(vy);  dvy_x = _dx(vy);  dvx_y = _dy(vx)
    dux   = _dx(ux);  duy_y = _dy(uy);  duy_x = _dx(uy);  dux_y = _dy(ux)
    div_u = dux + duy_y

    # Divergence of the solid stress (three-point second derivatives) and of the fluid stress
    ssdx = (-(4./3.)*_lapx(mu_s, vx) + _dx((2./3.)*mu_s*dvy_y)
            - _lapy(mu_s, vx) - _dy(mu_s*dvy_x)
            + _dx(ps))
    ssdy = (-_lapx(mu_s, vy) - _dx(mu_s*dvx_y)
            - (4./3.)*_lapy(mu_s, vy) + _dy((2./3.)*mu_s*dvx)
            + _dy(ps))
    fsdx = (_dx(-mu_f*((2*dux)   - (2./3.)*div_u))
          + _dy(-mu_f*(duy_x + dux_y)))
    fsdy = (_dx(-mu_f*(duy_x + dux_y))
          + _dy(-mu_f*((2*duy_y)  - (2./3.)*div_u)))

    # 1. Velocity predictor with the drag implicit (S8)
    b   = pg * beta; av  = rho_s*pf/dt;  au = rho_f*pg/dt; D   = av*au + b*(av + au)

    rvx = -rho_s*pf*(vx*dvx + vy*dvx_y) - phi*fsdx - ssdx
    rvy = (-rho_s*pf*(vx*dvy_x + vy*dvy_y) - phi*fsdy - ssdy - phi*rho_s*g + phi*dp_0)
    rux = -rho_f*pg*(ux*dux + uy*dux_y) - pg*fsdx
    ruy = (-rho_f*pg*(ux*duy_x + uy*duy_y) - pg*fsdy - pg*rho_f*g + pg*dp_0)

    usx = (au*ux + rux)*(av + b)/D + b*(av*vx + rvx)/D
    vsx = (av*vx + rvx + b*usx) / (av + b)
    usy = (au*uy + ruy)*(av + b)/D + b*(av*vy + rvy)/D
    vsy = (av*vy + rvy + b*usy) / (av + b)

    # response of v and u to a pressure-gradient correction, with the drag included (S12)
    a_s = (au*pf + b) / D
    a_f = (av*pg + b) / D

    # 2. Conservative MUSCL transport of the solid (S21)
    Fx = muscl_flux(phi, vx, axis=1)
    Fy = muscl_flux(phi, vy, axis=0)
    phi_new = phi - dt*((Fx - np.roll(Fx, 1, axis=1))/dx + (Fy - np.roll(Fy, 1, axis=0))/dy)

    # 3. Pressure correction (S22, S23):
    #   div( zeta grad p' ) = div(q*),  p' = p_per + Gbar*y,  mean vertical flux = q0y
    qsx  = phi_new*vsx + (1-phi_new)*usx
    qsy  = phi_new*vsy + (1-phi_new)*usy
    zeta = phi_new*a_s + (1-phi_new)*a_f
    p1, p2 = poisson_solve(poisson_factor(zeta), [_dx(qsx) + _dy(qsy), -_dy(zeta)])
    g1x, g1y = _dx(p1), _dy(p1)
    g2x, g2y = _dx(p2), _dy(p2)
    Gbar = (float(np.mean(qsy - zeta*g1y)) - q0y) / float(np.mean(zeta*(g2y + 1.0)))
    dPdx = g1x + Gbar*g2x
    dPdy = g1y + Gbar*(g2y + 1.0)

    vx = vsx - a_s*dPdx
    vy = vsy - a_s*dPdy
    ux = usx - a_f*dPdx
    uy = usy - a_f*dPdy

    # Advance state
    phi  = phi_new
    t   += dt
    step += 1
    phi_peak = max(phi_peak, float(phi.max()))

    if not np.all(np.isfinite(phi)):
        print(f"NaN at t={t:.5f}s  step={step}  "
              f"phi=[{np.nanmin(phi):.4f},{np.nanmax(phi):.4f}]")
        break

    if abs(t - next_save_t) < 1e-12 or t > next_save_t - 1e-12:
        qcy = float(np.mean(phi*vy + (1-phi)*uy))
        phi_hist.append(phi.copy())
        vy_hist.append(vy.copy())
        t_hist.append(t)
        qy_hist.append(qcy)
        div_res_max = max(div_res_max, float(np.abs(_dx(phi*vx + (1-phi)*ux) + _dy(phi*vy + (1-phi)*uy)).max()))
        if len(t_hist) % 100 == 1:
            print(f"t={t:.2f}s  phi=[{phi.min():.4f},{phi.max():.4f}]  qy_err={abs(qcy-q0y):.2e}  "
                  f"mean qx={float(np.mean(phi*vx+(1-phi)*ux)):.2e}  wall={time.time()-t_wall:.0f}s", flush=True)
        next_save_t += save_every
        next_save_t  = min(next_save_t, T_end)

print(f"\nDone. steps={step}  t_reached={t:.3f}s  wall={time.time()-t_wall:.0f}s")
print(f"max phi over run={phi_peak:.4f} (closure bound {phi_max} {'REACHED' if phi_peak >= phi_max else 'not reached'})")
print(f"solids conservation: |mean(phi)-mean(phi_0)| = {abs(float(phi.mean())-phi_mean0):.2e}")
print(f"max |div q| at saved times = {div_res_max:.2e}")

os.makedirs("Data_FB2D", exist_ok=True)
np.savez_compressed(os.path.join("Data_FB2D", f"fb2d_seed{seed}.npz"), t=np.array(t_hist), x=x_a, y=y_a,
                    phi=np.array(phi_hist), v_sy=np.array(vy_hist), qy=np.array(qy_hist), seed=seed)
print(f"Saved Data_FB2D/fb2d_seed{seed}.npz")
