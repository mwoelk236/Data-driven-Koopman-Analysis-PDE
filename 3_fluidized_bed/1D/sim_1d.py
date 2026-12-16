"""
Case Study 3, one-dimensional fluidized bed: training, validation, and test
trajectories of the two-fluid model (Sections 5.1 to 5.3 and S3.1).

    python sim_1d.py

Run from a terminal, not an IDE, as the trajectories run in parallel processes.

Outputs
  Data_FB1D/fb1d_seed<seed>.npz        full fields of each trajectory (phi, v_s, v_f)
  Test_Trial/U_data.npy, prime_U.npy   training snapshot pairs of phi - phi_0
  Paper_Data/fb1d_validation.npz       validation trajectory, key "truth" (steps, n)
  Paper_Data/fb1d_test.npz             test trajectory, key "truth" (steps, n)
"""

## 0) IMPORT PACKAGES
import os
import time
import numpy as np
from multiprocessing import Pool

# settings
TRAIN_SEEDS = list(range(1, 21))    # 20 training trajectories
VAL_SEED = 101                      # validation trajectory (choice of the tolerances)
TEST_SEED = 201                     # test trajectory
N_WORKERS = os.cpu_count()          # trajectories simulated in parallel
SUBTRACT_MEAN = True                # snapshots are phi - phi_0, the deviation from the uniform state
N_IC = 50                           # Fourier modes in the initial perturbation (wavelengths L/50 to L)
DATA_DIR = "Data_FB1D"              # full fields of each trajectory (long_run_1d.py uses another folder)

## 1) PARAMETERS (Table 3 of the paper, from Glasser et al. 1997, glass beads in air) (CGS units)
## Coordinate y points upward, gravity acts in -y, the fluid flows in +y.
rho_s = 2.2; rho_f = 0.0013; mu_f = 1.81e-4
g = 980.0; v_t = 142.0; n = 4.35
phi_p = 0.65; phi_0 = 0.57
C1 = 1.08 * 10.0; r = 0.3; A = 0.5
L = 100.0; Nx = 3000; dx = L / Nx  # dx = 0.0333 cm
x = np.linspace(0, L, Nx, endpoint=False)
phi_max = phi_p - 1e-3              # bound used only inside the closures

# time step parameters
CFL = 0.25; T_end = 20.0
dt_min = 1e-7; dt_max = 1e-4; macro_dt = 1e-2   # macro_dt is the sampling interval

## 2) OPERATORS
def ddx(f): return (np.roll(f,-1) - np.roll(f,1)) / (2*dx)
def ddx2(f): return (np.roll(f,-1) - 2*f + np.roll(f,1)) / dx**2
def muscl_flux(phi, v):
    dpL = phi - np.roll(phi, 1); dpR = np.roll(phi,-1) - phi
    slope = np.where(dpL*dpR>0, np.where(np.abs(dpL)<np.abs(dpR),dpL,dpR), 0.0)
    phiR = phi + 0.5*slope
    phiL = np.roll(phi,-1) - 0.5*np.roll(slope,-1)
    vf = 0.5*(v + np.roll(v,-1))
    return np.where(vf >= 0, phiR*vf, phiL*vf)

## 3) CLOSURES
def beta_func(phi):
    phic = np.clip(phi, 1e-8, phi_max)
    return (rho_s-rho_f)*g*phic / (v_t*(1-phic)**(n-1))

def dps_dphi_func(phi):
    phic = np.clip(phi, 1e-8, phi_max)
    et = np.exp(r*phic/(phi_p-phic)); de = r*phi_p/(phi_p-phic)**2
    return C1*et*(3*phic**2 + phic**3*de)

def ps_func(phi):
    phic = np.clip(phi, 1e-8, phi_max)
    return C1 * phic**3 * np.exp(r*phic/(phi_p - phic))

def mu_s_func(phi):
    phic = np.clip(phi, 1e-8, phi_max)
    return A*phic / (1 - (phic/phi_p)**(1.0/3.0))

def solid_stress_div(phi, v):
    return ddx(ps_func(phi)) - (4/3)*ddx(mu_s_func(phi)*ddx(v))

## 4) COMPUTE V* & U* (drag implicit)
def velocity_star(phi, v, u, rv, ru, dt):
    b  = np.maximum(1-phi, 1e-10) * beta_func(phi)
    ps = np.maximum(phi, 1e-10)
    pf = np.maximum(1-phi, 1e-10)
    av = rho_s*ps/dt;  au = rho_f*pf/dt
    D  = av*au + b*(av+au)
    RV = av*v + rv;    RU = au*u + ru
    us = (RU*(av+b) + b*RV) / D
    vs = (RV + b*us)  / (av+b)
    # response of v and u to a pressure-gradient correction, with the drag included
    a_s = (au*ps + b) / D
    a_f = (av*pf + b) / D
    return vs, us, a_s, a_f

## 5) PRESSURE (drag-coupled projection)
def pressure(phi_new, vs, us, a_s, a_f, q0):
    qs = phi_new*vs + (1.0 - phi_new)*us
    dp = (qs - q0) / (phi_new*a_s + (1.0 - phi_new)*a_f)
    v  = vs - a_s*dp
    u  = us - a_f*dp
    return v, u, dp

## 6) UNIFORM STATE AND INITIAL CONDITION
dp_0  = (phi_0*rho_s + (1-phi_0)*rho_f) * g   # magnitude of the hydrostatic pressure gradient
beta0 = beta_func(phi_0)
u_0   = phi_0*(rho_s-rho_f)*g / beta0         # upward fluid velocity of the uniform state

def initial_phi(seed, epsilon=1e-3, N_modes=N_IC):
    """Random Fourier perturbation of phi_0, variance epsilon^2/m^2 for mode m."""
    rng = np.random.RandomState(seed)          # same stream as np.random.seed(seed)
    phi = phi_0 * np.ones(Nx)
    for m in range(1, N_modes + 1):
        std = epsilon / m
        Am  = rng.normal(0, std)
        Bm  = rng.normal(0, std)
        phi += Am * np.cos(2*np.pi*m*x/L) + Bm * np.sin(2*np.pi*m*x/L)
    return phi

## 7) TIME LOOP (one trajectory)
def simulate(seed):
    t_wall = time.time()
    phi = initial_phi(seed)
    v = np.zeros(Nx); u = u_0 * np.ones(Nx)
    q0 = np.mean(phi*v + (1-phi)*u)
    phi_mean0 = phi.mean(); phi_peak = phi.max()
    phi_hist = [phi.copy()]; v_hist = [v.copy()]; u_hist = [u.copy()]; t_hist = [0.]

    t = 0.; step = 0
    n_macro = int(round(T_end / macro_dt))
    for i in range(n_macro):
        t_target = (i + 1) * macro_dt
        t_remaining = t_target - t
        while t_remaining > 1e-13:
            c_wave = np.sqrt(np.maximum(dps_dphi_func(phi)/rho_s, 1e-6))
            v_adv  = max(np.max(np.abs(v)), np.max(np.abs(u)), c_wave.max())
            dt     = min(float(np.clip(CFL*dx/v_adv, dt_min, dt_max)), t_remaining)

            ps = np.maximum(phi, 1e-10); pf = np.maximum(1-phi, 1e-10)
            advection_v = rho_s * ps * v * ddx(v); advection_u = rho_f * pf * u * ddx(u)
            ssd = solid_stress_div(phi, v)
            rv = -ssd + ps*dp_0 + (4/3)*ps*mu_f*ddx2(u) - phi*rho_s*g - advection_v
            ru =  pf*dp_0 + (4/3)*pf*mu_f*ddx2(u) - pf*rho_f*g - advection_u
            vs, us, a_s, a_f = velocity_star(phi, v, u, rv, ru, dt)

            F = muscl_flux(phi, v)
            pnew = phi - dt*(F - np.roll(F, 1))/dx
            v, u, _ = pressure(pnew, vs, us, a_s, a_f, q0)

            phi = pnew
            t += dt; step += 1; t_remaining -= dt
            phi_peak = max(phi_peak, phi.max())
            if not np.all(np.isfinite(phi)):
                raise RuntimeError(f"seed {seed}: NaN at t={t:.5f}s, step {step}")
        phi_hist.append(phi.copy()); v_hist.append(v.copy()); u_hist.append(u.copy())
        t_hist.append(t_target)

    # each worker saves its own trajectory, so the full fields are not passed back
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(DATA_DIR, f"fb1d_seed{seed}.npz"), t=np.array(t_hist), x=x,
                        phi=np.array(phi_hist), v_s=np.array(v_hist), v_f=np.array(u_hist), seed=seed)
    out = dict(seed=seed, phi_peak=phi_peak, mean_drift=abs(phi.mean() - phi_mean0),
               steps=step, wall=time.time() - t_wall)
    print(f"  seed {seed:3d} done: phi=[{phi.min():.4f},{phi.max():.4f}]  "
          f"max phi={phi_peak:.4f}  steps={step}  wall={out['wall']:.0f}s", flush=True)
    return out

## 8) MAIN
def load(seed):
    return np.load(os.path.join(DATA_DIR, f"fb1d_seed{seed}.npz"))

def snapshots(seed):
    """(steps, n) snapshot array of one trajectory."""
    phi = load(seed)["phi"]
    return phi - phi_0 if SUBTRACT_MEAN else phi

def main():
    seeds = TRAIN_SEEDS + [VAL_SEED, TEST_SEED]
    print(f"u_0={u_0:.4f} cm/s | Nx={Nx} | L={L} cm | T_end={T_end} s | sampling {macro_dt} s")
    print(f"Simulating {len(seeds)} trajectories on {N_WORKERS} workers")
    t0 = time.time()
    with Pool(N_WORKERS) as pool:
        results = pool.map(simulate, seeds)

    # training snapshot pairs, formed within each trajectory
    U_list, P_list = [], []
    for s in TRAIN_SEEDS:
        traj = snapshots(s)
        U_list.append(traj[:-1, :].T); P_list.append(traj[1:, :].T)
    U_data = np.hstack(U_list); del U_list          # (n, trials*(steps-1))
    prime_U = np.hstack(P_list); del P_list
    os.makedirs("Test_Trial", exist_ok=True)
    np.save(os.path.join("Test_Trial", "U_data.npy"), U_data)
    np.save(os.path.join("Test_Trial", "prime_U.npy"), prime_U)
    n_pairs, n_grid = U_data.shape[1], U_data.shape[0]
    del U_data, prime_U

    # validation and test trajectories
    os.makedirs("Paper_Data", exist_ok=True)
    for name, s in (("validation", VAL_SEED), ("test", TEST_SEED)):
        np.savez(os.path.join("Paper_Data", f"fb1d_{name}.npz"),
                 truth=snapshots(s), t=load(s)["t"], x=x, seed=s)

    peak = max(r["phi_peak"] for r in results)
    drift = max(r["mean_drift"] for r in results)
    print(f"\nDone in {time.time()-t0:.0f}s. Training pairs: {n_pairs}, n = {n_grid}")
    print(f"max phi over all runs = {peak:.4f} (closure bound {phi_max:.3f} "
          f"{'REACHED' if peak >= phi_max else 'not reached'}), max mean drift = {drift:.1e}")


if __name__ == "__main__":
    main()
