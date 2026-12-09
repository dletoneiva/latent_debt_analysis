"""
Experiment 2 (Data Generation): Latent Debt Dynamics and Window Sizing Impact.

Runs the 90-day stitched latent-debt experiment (Hard IC, Soft Interface,
and Unconstrained modes) and the window-sizing sweep (T_w in {1, 5, 10, 15, 30}
days), saving all numerical outputs so plotting can be iterated without
retraining:
  - results/exp2_latent_debt_metrics.csv
  - results/exp2_latent_debt_data.npz
"""

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ==============================================================================
# 1. Configuration
# ==============================================================================
OUT_RES_DIR = Path("results")
OUT_RES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BETA_TRUE = 0.30
GAMMA_TRUE = 0.10
BETA_BIASED_W1 = 0.50
U0 = np.array([0.99, 0.01, 0.00], dtype=np.float64)

STITCH_HORIZON = 90.0
STITCH_WINDOWS = [(0.0, 30.0), (30.0, 60.0), (60.0, 90.0)]
SWEEP_HORIZON = 30.0
WINDOW_SIZES = [1, 5, 10, 15, 30]

ADAM_STEPS_90D = 1200
LBFGS_STEPS_90D = 150
ADAM_STEPS_SWEEP = 1000
LBFGS_STEPS_SWEEP = 120


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 2. Exact SIR Flow, Variational Matrix M_k, and Latent Debt Seminorms D_k
# ==============================================================================
def sir_rhs_np(t, u, beta, gamma):
    s, i, r = u
    return np.array([
        -beta * s * i,
        beta * s * i - gamma * i,
        gamma * i,
    ], dtype=np.float64)


def sir_state_jacobian_np(u, beta, gamma):
    """State Jacobian J_u = d(rhs)/du at state u = (S, I, R)."""
    s, i, _ = u
    return np.array([
        [-beta * i, -beta * s, 0.0],
        [beta * i, beta * s - gamma, 0.0],
        [0.0, gamma, 0.0],
    ], dtype=np.float64)


def integrate_sir_rk4(t_grid, u0, beta, gamma, dt_max=0.05):
    """
    Fixed-step RK4 integration on t_grid with automatic internal sub-stepping
    (dt <= dt_max) so coarse evaluation grids never violate RK4 stability.
    """
    t_grid = np.asarray(t_grid, dtype=np.float64).reshape(-1)
    y = np.zeros((len(t_grid), 3), dtype=np.float64)
    y[0] = np.asarray(u0, dtype=np.float64).reshape(3)

    for k in range(len(t_grid) - 1):
        t_a = float(t_grid[k])
        t_b = float(t_grid[k + 1])
        span = t_b - t_a
        if span == 0.0:
            y[k + 1] = y[k]
            continue

        n_sub = max(int(np.ceil(abs(span) / dt_max)), 1)
        dt = span / n_sub
        yk = y[k].copy()
        t = t_a
        for _ in range(n_sub):
            k1 = sir_rhs_np(t, yk, beta, gamma)
            k2 = sir_rhs_np(t + 0.5 * dt, yk + 0.5 * dt * k1, beta, gamma)
            k3 = sir_rhs_np(t + 0.5 * dt, yk + 0.5 * dt * k2, beta, gamma)
            k4 = sir_rhs_np(t + dt, yk + dt * k3, beta, gamma)
            yk = yk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += dt
        y[k + 1] = yk

    return y


def propagate_variational_matrix(t_start, t_end, u_ref_start, beta, gamma, n_steps=300):
    """
    Integrates dM/dt = J_u(u_ref(t)) M(t) from M(t_start) = I_3 over [t_start, t_end]
    using 4th-order Runge-Kutta along the reference trajectory.
    """
    t_sub = np.linspace(t_start, t_end, n_steps + 1)
    u_sub = integrate_sir_rk4(t_sub, u_ref_start, beta, gamma, dt_max=0.05)
    M = np.eye(3, dtype=np.float64)

    for k in range(n_steps):
        dt = t_sub[k + 1] - t_sub[k]
        u_a = u_sub[k]
        u_b = u_sub[k + 1]
        u_m = 0.5 * (u_a + u_b)
        J_a = sir_state_jacobian_np(u_a, beta, gamma)
        J_m = sir_state_jacobian_np(u_m, beta, gamma)
        J_b = sir_state_jacobian_np(u_b, beta, gamma)

        k1 = J_a @ M
        k2 = J_m @ (M + 0.5 * dt * k1)
        k3 = J_m @ (M + 0.5 * dt * k2)
        k4 = J_b @ (M + dt * k3)
        M = M + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return M, u_sub[-1]


def latent_debt_seminorm(delta_u, mode="W_lat"):
    """
    Computes D_k = sqrt(delta_u^T W delta_u) for:
      - 'W_S':   W = diag(1, 0, 0)
      - 'W_lat': W = diag(1, 0, 1)
      - 'I_3':   W = I_3
    """
    du = np.asarray(delta_u, dtype=np.float64).reshape(3)
    if mode == "W_S":
        w = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    elif mode == "W_lat":
        w = np.array([1.0, 0.0, 1.0], dtype=np.float64)
    elif mode == "I_3":
        w = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    else:
        raise ValueError(f"Unknown weight mode: {mode}")
    return float(np.sqrt(np.sum(w * (du ** 2))))


# ==============================================================================
# 3. SIR PINN Model & Window Training Helpers
# ==============================================================================
class SIRNet(nn.Module):
    def __init__(self, hidden_dim=128, num_hidden=3):
        super().__init__()
        layers = [nn.Linear(1, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 3))
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t_norm):
        if t_norm.ndim == 1:
            t_norm = t_norm.unsqueeze(1)
        return self.net(t_norm)


def predict_states(model, t_phys, t0, t1, mode, u0_buf, prev_model=None, prev_bounds=None):
    """
    Evaluates u_hat(t) on physical time t_phys in [t0, t1] (always returning (N, 3)):
      - 'hard_ic':        u_hat(t) = u0_buf + (t - t0) * N(t_norm)
      - 'soft_interface': u_hat(t) = N(t_norm) with boundary penalty to prev window
      - 'unconstrained':  u_hat(t) = N(t_norm) with no boundary enforcement
    """
    if t_phys.ndim == 1:
        t_phys = t_phys.unsqueeze(1)
    u0_vec = u0_buf.reshape(1, 3)

    span = max(float(t1 - t0), 1e-8)
    t_norm = ((t_phys - float(t0)) / span) * 2.0 - 1.0
    raw = model(t_norm)
    if raw.ndim == 1:
        raw = raw.unsqueeze(0)

    if mode == "hard_ic":
        dt_tensor = t_phys - float(t0)
        u_hat = u0_vec + dt_tensor * raw
        ic_pen = torch.tensor(0.0, device=t_phys.device, dtype=t_phys.dtype)
        return u_hat, ic_pen

    u_hat = raw
    ic_pen = torch.tensor(0.0, device=t_phys.device, dtype=t_phys.dtype)
    if mode == "soft_interface":
        t0_t = torch.tensor([[float(t0)]], device=t_phys.device, dtype=t_phys.dtype)
        t0_norm = ((t0_t - float(t0)) / span) * 2.0 - 1.0
        u_start = model(t0_norm).reshape(3)
        if prev_model is not None and prev_bounds is not None:
            p0, p1 = prev_bounds
            p_span = max(float(p1 - p0), 1e-8)
            p_end_norm = ((t0_t - float(p0)) / p_span) * 2.0 - 1.0
            with torch.no_grad():
                u_target = prev_model(p_end_norm).reshape(3)
        else:
            u_target = u0_vec.reshape(3)
        ic_pen = torch.mean((u_start - u_target) ** 2)

    return u_hat, ic_pen


def sir_residuals_torch(u_hat, t_phys, beta_val, gamma_val):
    """Computes ODE residuals (f_S, f_I, f_R) via autograd."""
    if t_phys.ndim == 1:
        t_phys = t_phys.unsqueeze(1)
    if u_hat.ndim == 1:
        u_hat = u_hat.unsqueeze(0)

    s = u_hat[:, 0:1]
    i = u_hat[:, 1:2]
    r = u_hat[:, 2:3]

    ds_dt = torch.autograd.grad(s, t_phys, torch.ones_like(s), create_graph=True, retain_graph=True)[0]
    di_dt = torch.autograd.grad(i, t_phys, torch.ones_like(i), create_graph=True, retain_graph=True)[0]
    dr_dt = torch.autograd.grad(r, t_phys, torch.ones_like(r), create_graph=True, retain_graph=True)[0]

    f_s = ds_dt + beta_val * s * i
    f_i = di_dt - beta_val * s * i + gamma_val * i
    f_r = dr_dt - gamma_val * i
    return f_s, f_i, f_r


def train_window_pinn(
    t0,
    t1,
    i_obs_np,
    u0_init_np,
    mode="hard_ic",
    beta_fixed=None,
    gamma_fixed=None,
    init_beta=0.25,
    init_gamma=0.15,
    adam_steps=1000,
    lbfgs_steps=120,
    n_colloc=121,
    prev_model=None,
    prev_bounds=None,
    device=None,
):
    """
    Trains a SIRNet on window [t0, t1] given daily I observations i_obs_np
    at integer days t = int(t0), ..., int(t1).
    When beta_fixed or gamma_fixed is provided, that parameter is held fixed;
    otherwise it is learned jointly with the network weights.
    """
    if device is None:
        device = get_device()

    model = SIRNet(hidden_dim=128, num_hidden=3).to(device)
    u0_buf = torch.tensor(np.asarray(u0_init_np, dtype=np.float64).reshape(3), dtype=torch.float32, device=device)

    t_obs_np = np.arange(int(round(t0)), int(round(t1)) + 1, dtype=np.float64).reshape(-1, 1)
    t_obs = torch.tensor(t_obs_np, dtype=torch.float32, device=device)
    i_obs = torch.tensor(np.asarray(i_obs_np, dtype=np.float64).reshape(-1, 1), dtype=torch.float32, device=device)

    t_col_np = np.linspace(t0, t1, max(int(n_colloc), 11), dtype=np.float64).reshape(-1, 1)
    t_col = torch.tensor(t_col_np, dtype=torch.float32, device=device, requires_grad=True)

    learn_beta = beta_fixed is None
    learn_gamma = gamma_fixed is None
    params = list(model.parameters())

    if learn_beta:
        raw_beta = nn.Parameter(
            torch.tensor(np.log(np.exp(init_beta) - 1.0), dtype=torch.float32, device=device)
        )
        params.append(raw_beta)
    else:
        raw_beta = None
        beta_const = torch.tensor(float(beta_fixed), dtype=torch.float32, device=device)

    if learn_gamma:
        raw_gamma = nn.Parameter(
            torch.tensor(np.log(np.exp(init_gamma) - 1.0), dtype=torch.float32, device=device)
        )
        params.append(raw_gamma)
    else:
        raw_gamma = None
        gamma_const = torch.tensor(float(gamma_fixed), dtype=torch.float32, device=device)

    def current_beta_gamma():
        b = torch.nn.functional.softplus(raw_beta) if learn_beta else beta_const
        g = torch.nn.functional.softplus(raw_gamma) if learn_gamma else gamma_const
        return b, g

    def loss_fn():
        b, g = current_beta_gamma()
        u_obs_pred, _ = predict_states(model, t_obs, t0, t1, mode, u0_buf, prev_model, prev_bounds)
        loss_data = torch.mean((u_obs_pred[:, 1:2] - i_obs) ** 2)

        u_col_pred, ic_pen = predict_states(model, t_col, t0, t1, mode, u0_buf, prev_model, prev_bounds)
        f_s, f_i, f_r = sir_residuals_torch(u_col_pred, t_col, b, g)
        loss_phys = torch.mean(f_s ** 2 + f_i ** 2 + f_r ** 2)

        w_ic = 50.0 if mode == "soft_interface" else 0.0
        return loss_data + loss_phys + w_ic * ic_pen

    opt_adam = torch.optim.Adam(params, lr=1.5e-3)
    for _ in range(adam_steps):
        opt_adam.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt_adam.step()

    if lbfgs_steps > 0:
        opt_lbfgs = torch.optim.LBFGS(
            params,
            lr=0.5,
            max_iter=lbfgs_steps,
            history_size=20,
            line_search_fn="strong_wolfe",
        )

        def closure():
            opt_lbfgs.zero_grad()
            l_val = loss_fn()
            l_val.backward()
            return l_val

        opt_lbfgs.step(closure)

    model.eval()
    b_val, g_val = current_beta_gamma()
    beta_est = float(b_val.detach().cpu().item())
    gamma_est = float(g_val.detach().cpu().item())

    n_fine = max(int(round(t1 - t0)) * 10 + 1, 21)
    t_fine_np = np.linspace(t0, t1, n_fine, dtype=np.float64)
    t_fine = torch.tensor(t_fine_np.reshape(-1, 1), dtype=torch.float32, device=device)
    with torch.no_grad():
        u_fine, _ = predict_states(model, t_fine, t0, t1, mode, u0_buf, prev_model, prev_bounds)
        u_fine_np = np.asarray(u_fine.detach().cpu().numpy(), dtype=np.float64).reshape(n_fine, 3)

    return {
        "model": model,
        "bounds": (t0, t1),
        "t_fine": t_fine_np.reshape(-1),
        "u_fine": u_fine_np,
        "u_start": u_fine_np[0].copy().reshape(3),
        "u_end": u_fine_np[-1].copy().reshape(3),
        "beta_est": beta_est,
        "gamma_est": gamma_est,
    }


# ==============================================================================
# 4. Part 1: 90-Day Stitched Latent Debt Experiment
# ==============================================================================
def run_90day_latent_debt(device):
    t_full = np.arange(0.0, STITCH_HORIZON + 1.0, 1.0, dtype=np.float64)
    u_ref_full = integrate_sir_rk4(t_full, U0, BETA_TRUE, GAMMA_TRUE)

    modes = ["hard_ic", "soft_interface", "unconstrained"]
    results = {}

    for idx_m, mode in enumerate(modes):
        set_seed(SEED + idx_m * 10)
        prev_model = None
        prev_bounds = None
        u0_curr = U0.copy()

        t_segs = []
        u_segs = []
        win_records = []

        for w_idx, (t0, t1) in enumerate(STITCH_WINDOWS):
            i_slice = u_ref_full[int(t0):int(t1) + 1, 1]
            beta_fix = BETA_BIASED_W1 if w_idx == 0 else BETA_TRUE

            out = train_window_pinn(
                t0=t0,
                t1=t1,
                i_obs_np=i_slice,
                u0_init_np=u0_curr,
                mode=mode,
                beta_fixed=beta_fix,
                gamma_fixed=GAMMA_TRUE,
                adam_steps=ADAM_STEPS_90D,
                lbfgs_steps=LBFGS_STEPS_90D,
                n_colloc=121,
                prev_model=prev_model,
                prev_bounds=prev_bounds,
                device=device,
            )

            t_seg = np.asarray(out["t_fine"], dtype=np.float64).reshape(-1)
            u_seg = np.asarray(out["u_fine"], dtype=np.float64).reshape(-1, 3)
            if w_idx == 0:
                t_segs.append(t_seg)
                u_segs.append(u_seg)
            else:
                t_segs.append(t_seg[1:])
                u_segs.append(u_seg[1:])

            win_records.append({
                "w_idx": w_idx,
                "t0": t0,
                "t1": t1,
                "beta_used": beta_fix,
                "u_start": out["u_start"],
                "u_end": out["u_end"],
            })

            prev_model = out["model"]
            prev_bounds = (t0, t1)
            u0_curr = out["u_end"].copy()

        t_cat = np.concatenate([np.asarray(s, dtype=np.float64).reshape(-1) for s in t_segs])
        u_cat = np.concatenate([np.asarray(s, dtype=np.float64).reshape(-1, 3) for s in u_segs], axis=0)
        u_ref_cat = integrate_sir_rk4(t_cat, U0, BETA_TRUE, GAMMA_TRUE)
        global_max_simplex_err = float(np.max(np.abs(np.sum(u_cat, axis=1) - 1.0)))

        boundaries = []
        for w_idx, rec in enumerate(win_records):
            t_b = rec["t1"]
            u_pinn_b = rec["u_end"]
            u_ref_b = u_ref_full[int(round(t_b))]
            du_b = u_pinn_b - u_ref_b

            d_ws = latent_debt_seminorm(du_b, "W_S")
            d_wlat = latent_debt_seminorm(du_b, "W_lat")
            d_i3 = latent_debt_seminorm(du_b, "I_3")
            boundary_simplex_err = float(abs(np.sum(u_pinn_b) - 1.0))

            if w_idx == 0:
                d_var_wlat = d_wlat
                d_var_i3 = d_i3
            else:
                prev_rec = win_records[w_idx - 1]
                u_ref_prev = u_ref_full[int(round(prev_rec["t1"]))]
                du_prev = prev_rec["u_end"] - u_ref_prev
                M_k, _ = propagate_variational_matrix(
                    prev_rec["t1"], t_b, u_ref_prev, BETA_TRUE, GAMMA_TRUE
                )
                du_pred = M_k @ du_prev
                d_var_wlat = latent_debt_seminorm(du_pred, "W_lat")
                d_var_i3 = latent_debt_seminorm(du_pred, "I_3")

            # Jump at internal interface t_b (between current window end and next window start)
            if w_idx < len(win_records) - 1:
                jump_at_tb = float(np.linalg.norm(win_records[w_idx + 1]["u_start"] - rec["u_end"]))
            else:
                jump_at_tb = 0.0

            boundaries.append({
                "mode": mode,
                "boundary_day": t_b,
                "du_S": float(du_b[0]),
                "du_I": float(du_b[1]),
                "du_R": float(du_b[2]),
                "D_WS": d_ws,
                "D_Wlat": d_wlat,
                "D_I3": d_i3,
                "D_var_Wlat": d_var_wlat,
                "D_var_I3": d_var_i3,
                "jump_norm": jump_at_tb,
                "boundary_simplex_err": boundary_simplex_err,
                "max_simplex_err": global_max_simplex_err,
            })

        print(f"[{mode}] global max |S+I+R-1| = {global_max_simplex_err:.4e}")
        results[mode] = {
            "t": t_cat,
            "u": u_cat,
            "u_ref": u_ref_cat,
            "boundaries": boundaries,
        }

    return results


# ==============================================================================
# 5. Part 2: Window Sizing Sweep T_w in {1, 5, 10, 15, 30} Days
# ==============================================================================
def run_window_size_sweep(device):
    t_daily = np.arange(0.0, SWEEP_HORIZON + 1.0, 1.0, dtype=np.float64)
    u_ref_daily = integrate_sir_rk4(t_daily, U0, BETA_TRUE, GAMMA_TRUE)

    sweep_rows = []

    for idx_w, tw in enumerate(WINDOW_SIZES):
        set_seed(SEED + 100 + idx_w * 10)
        n_wins = int(SWEEP_HORIZON // tw)
        u0_curr = U0.copy()

        t_segs = []
        u_segs = []
        beta_errs = []
        gamma_errs = []
        d_wlat_list = []
        d_i3_list = []

        for w_idx in range(n_wins):
            t0 = float(w_idx * tw)
            t1 = float((w_idx + 1) * tw)
            i_slice = u_ref_daily[int(t0):int(t1) + 1, 1]

            out = train_window_pinn(
                t0=t0,
                t1=t1,
                i_obs_np=i_slice,
                u0_init_np=u0_curr,
                mode="hard_ic",
                beta_fixed=None,
                gamma_fixed=None,
                init_beta=0.22,
                init_gamma=0.14,
                adam_steps=ADAM_STEPS_SWEEP,
                lbfgs_steps=LBFGS_STEPS_SWEEP,
                n_colloc=max(tw * 5 + 1, 41),
                device=device,
            )

            t_seg = np.asarray(out["t_fine"], dtype=np.float64).reshape(-1)
            u_seg = np.asarray(out["u_fine"], dtype=np.float64).reshape(-1, 3)
            if w_idx == 0:
                t_segs.append(t_seg)
                u_segs.append(u_seg)
            else:
                t_segs.append(t_seg[1:])
                u_segs.append(u_seg[1:])

            beta_errs.append(abs(out["beta_est"] - BETA_TRUE))
            gamma_errs.append(abs(out["gamma_est"] - GAMMA_TRUE))

            u_ref_end = u_ref_daily[int(round(t1))]
            du_end = out["u_end"] - u_ref_end
            d_wlat_list.append(latent_debt_seminorm(du_end, "W_lat"))
            d_i3_list.append(latent_debt_seminorm(du_end, "I_3"))

            u0_curr = out["u_end"].copy()

        t_cat = np.concatenate([np.asarray(s, dtype=np.float64).reshape(-1) for s in t_segs])
        u_cat = np.concatenate([np.asarray(s, dtype=np.float64).reshape(-1, 3) for s in u_segs], axis=0)
        u_ref_cat = integrate_sir_rk4(t_cat, U0, BETA_TRUE, GAMMA_TRUE)

        rmse_latent_sr = float(np.sqrt(np.mean((u_cat[:, [0, 2]] - u_ref_cat[:, [0, 2]]) ** 2)))
        rmse_obs_i = float(np.sqrt(np.mean((u_cat[:, 1] - u_ref_cat[:, 1]) ** 2)))

        sweep_rows.append({
            "T_w": tw,
            "n_windows": n_wins,
            "mean_abs_err_beta": float(np.mean(beta_errs)),
            "mean_abs_err_gamma": float(np.mean(gamma_errs)),
            "rmse_latent_SR": rmse_latent_sr,
            "rmse_obs_I": rmse_obs_i,
            "max_D_Wlat": float(np.max(d_wlat_list)),
            "final_D_Wlat": float(d_wlat_list[-1]),
            "final_D_I3": float(d_i3_list[-1]),
        })

    return sweep_rows


# ==============================================================================
# 6. Save CSV & NPZ Outputs
# ==============================================================================
def save_outputs(
    stitch_results,
    sweep_rows,
    csv_path=OUT_RES_DIR / "exp2_latent_debt_metrics.csv",
    npz_path=OUT_RES_DIR / "exp2_latent_debt_data.npz",
):
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "section", "mode_or_Tw", "boundary_day",
            "D_WS", "D_Wlat", "D_I3", "D_var_Wlat", "D_var_I3",
            "jump_norm", "boundary_simplex_err",
            "mean_abs_err_beta", "mean_abs_err_gamma", "rmse_latent_SR", "rmse_obs_I"
        ])

        for mode, payload in stitch_results.items():
            for b in payload["boundaries"]:
                writer.writerow([
                    "stitch_90d", mode, b["boundary_day"],
                    f"{b['D_WS']:.6e}", f"{b['D_Wlat']:.6e}", f"{b['D_I3']:.6e}",
                    f"{b['D_var_Wlat']:.6e}", f"{b['D_var_I3']:.6e}",
                    f"{b['jump_norm']:.6e}", f"{b['boundary_simplex_err']:.6e}",
                    "", "", "", ""
                ])

        for r in sweep_rows:
            writer.writerow([
                "window_sweep", f"Tw={r['T_w']}", SWEEP_HORIZON,
                "", f"{r['final_D_Wlat']:.6e}", f"{r['final_D_I3']:.6e}", "", "",
                "", "",
                f"{r['mean_abs_err_beta']:.6e}", f"{r['mean_abs_err_gamma']:.6e}",
                f"{r['rmse_latent_SR']:.6e}", f"{r['rmse_obs_I']:.6e}"
            ])

    npz_payload = {
        "stitch_t": stitch_results["hard_ic"]["t"],
        "stitch_u_ref": stitch_results["hard_ic"]["u_ref"],
        "stitch_boundary_days": np.array([b["boundary_day"] for b in stitch_results["hard_ic"]["boundaries"]]),
        "stitch_hard_ic_D_WS": np.array([b["D_WS"] for b in stitch_results["hard_ic"]["boundaries"]]),
        "stitch_hard_ic_D_Wlat": np.array([b["D_Wlat"] for b in stitch_results["hard_ic"]["boundaries"]]),
        "stitch_hard_ic_D_I3": np.array([b["D_I3"] for b in stitch_results["hard_ic"]["boundaries"]]),
        "stitch_hard_ic_D_var_Wlat": np.array([b["D_var_Wlat"] for b in stitch_results["hard_ic"]["boundaries"]]),
        "stitch_hard_ic_D_var_I3": np.array([b["D_var_I3"] for b in stitch_results["hard_ic"]["boundaries"]]),
        "sweep_T_w": np.array([r["T_w"] for r in sweep_rows], dtype=np.float64),
        "sweep_mean_abs_err_beta": np.array([r["mean_abs_err_beta"] for r in sweep_rows], dtype=np.float64),
        "sweep_mean_abs_err_gamma": np.array([r["mean_abs_err_gamma"] for r in sweep_rows], dtype=np.float64),
        "sweep_rmse_latent_SR": np.array([r["rmse_latent_SR"] for r in sweep_rows], dtype=np.float64),
        "sweep_rmse_obs_I": np.array([r["rmse_obs_I"] for r in sweep_rows], dtype=np.float64),
        "sweep_max_D_Wlat": np.array([r["max_D_Wlat"] for r in sweep_rows], dtype=np.float64),
        "sweep_final_D_Wlat": np.array([r["final_D_Wlat"] for r in sweep_rows], dtype=np.float64),
        "sweep_final_D_I3": np.array([r["final_D_I3"] for r in sweep_rows], dtype=np.float64),
    }

    for mode, payload in stitch_results.items():
        npz_payload[f"stitch_{mode}_u"] = payload["u"]
        npz_payload[f"stitch_{mode}_jumps_30_60"] = np.array(
            [payload["boundaries"][0]["jump_norm"], payload["boundaries"][1]["jump_norm"]],
            dtype=np.float64,
        )

    np.savez_compressed(npz_path, **npz_payload)
    print(f"Saved metrics CSV: {csv_path}")
    print(f"Saved data NPZ:    {npz_path}")


def main():
    device = get_device()
    print(f"Running Experiment 2 data generation on device: {device}")
    stitch_results = run_90day_latent_debt(device)
    sweep_rows = run_window_size_sweep(device)
    save_outputs(stitch_results, sweep_rows)
    print("Experiment 2 data generation completed.")


if __name__ == "__main__":
    main()