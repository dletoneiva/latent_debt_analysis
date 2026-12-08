"""
Experiment 1 (Part 2): Trained-PINN Schur Complement Verification & Sub-Threshold Regime.

Directly validates Section 2.2, Section 3.2, and Appendix A on trained Hard IC PINNs
(3x128 Tanh MLP, Glorot init, 5,000 Adam + 500 L-BFGS, unit scalarization weights).

For each scenario, evaluates all five spectral diagnostics
(lam_min, lam_max, kappa, rank_tau, log10_det) across:
  1. Fixed-weight PINN physics block H_phys (verifying kappa ~ 3 in early growth),
  2. Damped joint-space Schur complement H_red(eps) (computed exactly via QR + SVD
     Woodbury decomposition in float64 without forming dense P x P matrices or
     squaring the condition number),
  3. Exact classical ODE trajectory sensitivity matrix H_ODE on the same observations.

Scenarios:
  - Epidemic wave (beta=0.30, gamma=0.10, S0=0.99): T in {3, 7, 15, 30} days.
  - Sub-threshold decay (beta=0.05, gamma=0.10, S0=0.99, beta*S0 - gamma < 0): T = 15 days.

Outputs:
  results/exp1_schur_table.csv
  results/exp1_damping_sensitivity.csv
  results/exp1_metadata.json
"""

import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ==============================================================================
# 1. Configuration
# ==============================================================================
SEED = 42
Y0 = np.array([0.99, 0.01, 0.00], dtype=np.float64)

SCENARIOS = [
    {"label": "Epidemic (T=3d)",       "beta": 0.30, "gamma": 0.10, "T": 3.0},
    {"label": "Epidemic (T=7d)",       "beta": 0.30, "gamma": 0.10, "T": 7.0},
    {"label": "Epidemic (T=15d)",      "beta": 0.30, "gamma": 0.10, "T": 15.0},
    {"label": "Epidemic (T=30d)",      "beta": 0.30, "gamma": 0.10, "T": 30.0},
    {"label": "Sub-threshold (T=15d)", "beta": 0.05, "gamma": 0.10, "T": 15.0},
]

N_COLLOC = 151           # Uniform collocation points per window
OBS_STEP = 1.0           # Daily observations of I(t): t = 0, 1, ..., T
W_DATA = 1.0
W_PHYS = 1.0

HIDDEN_DIM = 128
NUM_HIDDEN = 3
ADAM_ITERS = 5000
ADAM_LR = 1e-3
LBFGS_MAX_ITER = 500

TAU_RANK = 1e-6
DEFAULT_EPS = 1e-8
EPS_GRID = [1e-12, 1e-10, 1e-8, 1e-6]

OUT_DIR = Path("results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 2. Exact SIR RK4 & Forward Sensitivity ODEs (float64)
# ==============================================================================
def sir_with_sensitivities(t, z, beta, gamma):
    S, I, R, Sb, Ib, Rb, Sg, Ig, Rg = z

    dS = -beta * S * I
    dI = beta * S * I - gamma * I
    dR = gamma * I

    dSb = -beta * I * Sb - beta * S * Ib - S * I
    dIb = beta * I * Sb + (beta * S - gamma) * Ib + S * I
    dRb = gamma * Ib

    dSg = -beta * I * Sg - beta * S * Ig
    dIg = beta * I * Sg + (beta * S - gamma) * Ig - I
    dRg = gamma * Ig + I

    return np.array([dS, dI, dR, dSb, dIb, dRb, dSg, dIg, dRg], dtype=np.float64)


def rk4_integrate(rhs, t_eval, y0, args=(), substeps=4):
    y = np.zeros((len(y0), len(t_eval)), dtype=np.float64)
    y[:, 0] = y0
    for k in range(len(t_eval) - 1):
        t = t_eval[k]
        h = (t_eval[k + 1] - t) / substeps
        yk = y[:, k].copy()
        for _ in range(substeps):
            k1 = rhs(t, yk, *args)
            k2 = rhs(t + 0.5 * h, yk + 0.5 * h * k1, *args)
            k3 = rhs(t + 0.5 * h, yk + 0.5 * h * k2, *args)
            k4 = rhs(t + h, yk + h * k3, *args)
            yk = yk + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += h
        y[:, k + 1] = yk
    return y


def spectral_diagnostics(H, tau=TAU_RANK):
    """Compute the five spectral diagnostics defined in Section 3.2."""
    H_sym = 0.5 * (H + H.T)
    eigvals = np.linalg.eigvalsh(H_sym)
    lam_min = float(max(eigvals[0], 0.0))  # avoid negatives due to numerical roundoff
    lam_max = float(max(eigvals[1], 0.0))
    kappa = lam_max / lam_min if lam_min > 0 else np.inf
    rank_tau = int(np.sum(eigvals > tau * lam_max)) if lam_max > 0 else 0
    log10_det = float(np.log10(lam_min * lam_max)) if lam_min * lam_max > 0 else -np.inf
    return {
        "lam_min": lam_min,
        "lam_max": lam_max,
        "kappa": kappa,
        "rank_tau": rank_tau,
        "log10_det": log10_det,
    }


# ==============================================================================
# 3. Hard IC PINN Architecture & Training
# ==============================================================================
class HardICSIRPINN(nn.Module):
    """
    Fully connected Tanh MLP with Hard IC enforcement:
      u_hat(t; theta) = u0 + ((t - t0) / (tf - t0)) * N((t - t0) / (tf - t0); theta)
    Physical time derivatives du_hat/dt are obtained via autograd w.r.t. physical t.
    """

    def __init__(self, u0, t0, tf, hidden_dim=HIDDEN_DIM, num_hidden=NUM_HIDDEN):
        super().__init__()
        self.register_buffer("u0", torch.tensor(u0, dtype=torch.float32))
        self.t0 = float(t0)
        self.span = float(tf - t0)

        layers = [nn.Linear(1, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 3))
        self.net = nn.Sequential(*layers)

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t_phys):
        t_norm = (t_phys - self.t0) / self.span
        return self.u0 + t_norm * self.net(t_norm)


def compute_sir_residuals(model, t_phys, beta, gamma):
    """Evaluate (f_S, f_I, f_R) from Equation (6) using physical time derivatives."""
    u = model(t_phys)
    S, I, R = u[:, 0:1], u[:, 1:2], u[:, 2:3]

    dS = torch.autograd.grad(S.sum(), t_phys, create_graph=True)[0]
    dI = torch.autograd.grad(I.sum(), t_phys, create_graph=True)[0]
    dR = torch.autograd.grad(R.sum(), t_phys, create_graph=True)[0]

    f_S = dS + beta * S * I
    f_I = dI - beta * S * I + gamma * I
    f_R = dR - gamma * I
    return f_S, f_I, f_R


def train_pinn_at_reference(t_data_np, I_obs_np, t_colloc_np, u0, beta_ref, gamma_ref, device):
    """
    Train network weights theta at rho = (beta_ref, gamma_ref) into a low-residual
    basin (L_total << 1e-7) so that H_GN^total accurately approximates H_exact^total
    and H_phys / H_red can be compared directly against H_ODE at the exact same rho.
    """
    t0, tf = float(t_colloc_np[0]), float(t_colloc_np[-1])
    model = HardICSIRPINN(u0=u0, t0=t0, tf=tf).to(device)

    t_data = torch.tensor(t_data_np[:, None], dtype=torch.float32, device=device)
    I_obs = torch.tensor(I_obs_np[:, None], dtype=torch.float32, device=device)
    t_colloc = torch.tensor(t_colloc_np[:, None], dtype=torch.float32, device=device, requires_grad=True)

    # Phase 1: Adam
    adam = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
    for _ in range(ADAM_ITERS):
        adam.zero_grad()
        I_pred = model(t_data)[:, 1:2]
        l_data = torch.mean((I_pred - I_obs) ** 2)

        f_S, f_I, f_R = compute_sir_residuals(model, t_colloc, beta_ref, gamma_ref)
        l_phys = torch.mean(f_S ** 2 + f_I ** 2 + f_R ** 2)

        loss = W_DATA * l_data + W_PHYS * l_phys
        loss.backward()
        adam.step()

    # Phase 2: L-BFGS refinement
    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        max_iter=LBFGS_MAX_ITER,
        history_size=50,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        lbfgs.zero_grad()
        I_pred = model(t_data)[:, 1:2]
        l_data = torch.mean((I_pred - I_obs) ** 2)

        f_S, f_I, f_R = compute_sir_residuals(model, t_colloc, beta_ref, gamma_ref)
        l_phys = torch.mean(f_S ** 2 + f_I ** 2 + f_R ** 2)

        loss = W_DATA * l_data + W_PHYS * l_phys
        loss.backward()
        return loss

    lbfgs.step(closure)

    # Evaluate final losses
    with torch.enable_grad():
        I_pred = model(t_data)[:, 1:2]
        l_data_val = float(torch.mean((I_pred - I_obs) ** 2).item())
        f_S, f_I, f_R = compute_sir_residuals(model, t_colloc, beta_ref, gamma_ref)
        l_phys_val = float(torch.mean(f_S ** 2 + f_I ** 2 + f_R ** 2).item())

    return model, l_data_val, l_phys_val


# ==============================================================================
# 4. Exact float64 Jacobian Extraction & QR+SVD Woodbury Schur Complement
# ==============================================================================
def extract_weighted_jacobians_f64(model, t_data_np, t_colloc_np, beta_val, gamma_val):
    """
    Cast trained PINN to float64 on CPU and assemble the exact weighted residual
    Jacobians A_theta (M x P) and A_rho (M x 2), where M = N_data + 3 * N_c,
    satisfying:
      H_theta_theta = A_theta.T @ A_theta
      H_theta_rho   = A_theta.T @ A_rho
      H_rho_rho     = A_rho.T @ A_rho = W_PHYS * H_phys
    Matches Appendix A.2 Equations (A7)-(A10) with exact empirical MSE 2/N scaling.
    """
    model_f64 = copy.deepcopy(model).double().cpu()
    model_f64.eval()

    theta_params = list(model_f64.parameters())
    n_params = sum(p.numel() for p in theta_params)
    n_data = len(t_data_np)
    n_colloc = len(t_colloc_np)
    n_rows = n_data + 3 * n_colloc

    A_theta = np.zeros((n_rows, n_params), dtype=np.float64)
    A_rho = np.zeros((n_rows, 2), dtype=np.float64)

    scale_data = np.sqrt(2.0 * W_DATA / n_data)
    scale_phys = np.sqrt(2.0 * W_PHYS / n_colloc)

    def flatten_grads(grads):
        return torch.cat([g.reshape(-1) for g in grads]).detach().numpy()

    # 1) Data rows: sqrt(2 * w_data / N_data) * dI_hat / dtheta  (dI_hat / drho = 0)
    for j in range(n_data):
        t_pt = torch.tensor([[t_data_np[j]]], dtype=torch.float64)
        I_hat = model_f64(t_pt)[0, 1]
        grads_theta = torch.autograd.grad(I_hat, theta_params, retain_graph=False)
        A_theta[j, :] = scale_data * flatten_grads(grads_theta)

    # 2) Physics rows: sqrt(2 * w_phys / N_c) * df_c / d(theta, rho)
    beta_t = torch.tensor(beta_val, dtype=torch.float64, requires_grad=True)
    gamma_t = torch.tensor(gamma_val, dtype=torch.float64, requires_grad=True)

    row = n_data
    for m in range(n_colloc):
        t_pt = torch.tensor([[t_colloc_np[m]]], dtype=torch.float64, requires_grad=True)
        f_S, f_I, f_R = compute_sir_residuals(model_f64, t_pt, beta_t, gamma_t)
        res_list = (f_S[0, 0], f_I[0, 0], f_R[0, 0])

        for c_idx, f_val in enumerate(res_list):
            retain = (c_idx < 2)
            grads_all = torch.autograd.grad(
                f_val, theta_params + [beta_t, gamma_t],
                retain_graph=retain, allow_unused=True,
            )
            g_theta = [
                g if g is not None else torch.zeros_like(p)
                for g, p in zip(grads_all[:-2], theta_params)
            ]
            g_beta = grads_all[-2].item() if grads_all[-2] is not None else 0.0
            g_gamma = grads_all[-1].item() if grads_all[-1] is not None else 0.0

            A_theta[row, :] = scale_phys * flatten_grads(g_theta)
            A_rho[row, 0] = scale_phys * g_beta
            A_rho[row, 1] = scale_phys * g_gamma
            row += 1

    return A_theta, A_rho


def compute_schur_via_qr_svd(A_theta, A_rho, eps_list):
    """
    Exact Woodbury Schur complement via QR + SVD without ever forming A_theta @ A_theta.T
    (avoids squaring the condition number, remaining accurate even at eps = 1e-12):
      A_theta^T = Q R  =>  A_theta A_theta^T = R^T R = U diag(s^2) U^T
      H_red(eps) = sum_i (eps / (s_i^2 + eps)) * c_i c_i^T,  where C = U^T A_rho.
    """
    H_phys = A_rho.T @ A_rho
    H_phys = 0.5 * (H_phys + H_phys.T)

    M = A_theta.shape[0]
    R = np.linalg.qr(A_theta.T, mode="r")              # (min(P, M), M); never allocates Q
    U, s, _ = np.linalg.svd(R.T, full_matrices=True)   # U: (M, M), s: (min(P, M),)

    s2 = np.zeros(M, dtype=np.float64)
    s2[:len(s)] = s ** 2
    C = U.T @ A_rho  # (M, 2)

    H_red_dict = {}
    for eps in eps_list:
        w = eps / (s2 + eps)
        H_red = (C * w[:, None]).T @ C
        H_red = 0.5 * (H_red + H_red.T)
        H_red_dict[eps] = H_red

    return H_phys, H_red_dict


def verify_woodbury_identity():
    """
    Unit test: compare QR+SVD Woodbury Schur complement against direct dense
    stacked ridge least-squares on a tiny 3x8 PINN (no condition-number squaring
    and no catastrophic subtraction).
    """
    set_seed(123)
    toy_model = HardICSIRPINN(u0=Y0, t0=0.0, tf=5.0, hidden_dim=8, num_hidden=3)
    t_d = np.linspace(0.0, 5.0, 6)
    t_c = np.linspace(0.0, 5.0, 21)

    A_t, A_r = extract_weighted_jacobians_f64(toy_model, t_d, t_c, 0.30, 0.10)
    H_rr = A_r.T @ A_r
    P = A_t.shape[1]

    H_phys_w, H_red_w = compute_schur_via_qr_svd(A_t, A_r, EPS_GRID)
    assert np.allclose(H_rr, H_phys_w, rtol=1e-12, atol=1e-14)

    for eps in EPS_GRID:
        # Exact dense solve of min_X ||A_t X + A_r||_F^2 + eps ||X||_F^2
        A_stack = np.vstack([A_t, np.sqrt(eps) * np.eye(P)])
        B_stack = np.vstack([-A_r, np.zeros((P, 2))])
        X_opt, _, _, _ = np.linalg.lstsq(A_stack, B_stack, rcond=None)
        res = A_t @ X_opt + A_r
        H_red_dense = res.T @ res + eps * (X_opt.T @ X_opt)
        H_red_dense = 0.5 * (H_red_dense + H_red_dense.T)

        assert np.allclose(H_red_dense, H_red_w[eps], rtol=1e-10, atol=1e-13), (
            f"Woodbury mismatch at eps={eps}: max diff={np.max(np.abs(H_red_dense - H_red_w[eps])):.3e}"
        )

    print(f"[PASS] QR+SVD Woodbury Schur complement verified across eps={EPS_GRID} "
          f"(toy MLP P={P}, M={A_t.shape[0]}).")


# ==============================================================================
# 5. Main Benchmark Runner
# ==============================================================================
def run_experiment():
    t_start = time.time()
    verify_woodbury_identity()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Experiment 1 (Part 2) on device: {device}\n")

    main_rows = []
    damping_rows = []

    for idx, sc in enumerate(SCENARIOS, start=1):
        set_seed(SEED)
        label = sc["label"]
        beta_ref = sc["beta"]
        gamma_ref = sc["gamma"]
        T = sc["T"]
        growth_init = beta_ref * Y0[0] - gamma_ref

        t_data = np.arange(0.0, T + 1e-9, OBS_STEP, dtype=np.float64)
        t_colloc = np.linspace(0.0, T, N_COLLOC, dtype=np.float64)

        # Ground-truth ODE & exact forward sensitivities
        z0 = np.concatenate([Y0, np.zeros(6)])
        sol_data = rk4_integrate(sir_with_sensitivities, t_data, z0, args=(beta_ref, gamma_ref))
        sol_colloc = rk4_integrate(sir_with_sensitivities, t_colloc, z0, args=(beta_ref, gamma_ref))
        I_obs = sol_data[1]
        u_ref_colloc = sol_colloc[:3].T  # (N_c, 3)

        # Exact classical ODE sensitivity matrix on t_data (empirical MSE 2/N_data scaling)
        J_I_rho = np.column_stack([sol_data[4], sol_data[7]])
        H_ode = (2.0 * W_DATA / len(t_data)) * (J_I_rho.T @ J_I_rho)
        diag_ode = spectral_diagnostics(H_ode)

        # Train Hard IC PINN
        t0_sc = time.time()
        model, l_data, l_phys = train_pinn_at_reference(
            t_data, I_obs, t_colloc, Y0, beta_ref, gamma_ref, device
        )

        # Trajectory accuracy on collocation grid
        with torch.no_grad():
            t_c_dev = torch.tensor(t_colloc[:, None], dtype=torch.float32, device=device)
            u_hat = model(t_c_dev).cpu().numpy()
        rmse_I = float(np.sqrt(np.mean((u_hat[:, 1] - u_ref_colloc[:, 1]) ** 2)))
        rmse_SR = float(np.sqrt(np.mean((u_hat[:, [0, 2]] - u_ref_colloc[:, [0, 2]]) ** 2)))

        # Extract exact float64 Jacobians & QR+SVD Woodbury Schur complement
        A_theta, A_rho = extract_weighted_jacobians_f64(model, t_data, t_colloc, beta_ref, gamma_ref)
        H_phys, H_red_map = compute_schur_via_qr_svd(A_theta, A_rho, EPS_GRID)

        diag_phys = spectral_diagnostics(H_phys)
        H_red_default = H_red_map[DEFAULT_EPS]
        diag_red = spectral_diagnostics(H_red_default)

        # Verify Loewner order: 0 <= H_red <= H_phys
        loewner_min_eig = float(np.linalg.eigvalsh(H_phys - H_red_default)[0])
        assert loewner_min_eig >= -1e-12, f"Loewner violation: {loewner_min_eig}"

        elapsed_sc = time.time() - t0_sc
        print(
            f"[{idx}/{len(SCENARIOS)}] {label:<22} | "
            f"L_data={l_data:.2e}, L_phys={l_phys:.2e}, RMSE_SR={rmse_SR:.2e} | "
            f"kappa: phys={diag_phys['kappa']:.2f}, red={diag_red['kappa']:,.1f}, ODE={diag_ode['kappa']:,.1f} "
            f"({elapsed_sc:.1f}s)"
        )

        # Collect main table rows (3 matrices per scenario)
        for mat_name, d in [
            ("PINN fixed (H_phys)", diag_phys),
            (f"PINN Schur (H_red, eps={DEFAULT_EPS:.0e})", diag_red),
            ("ODE Fisher (H_ODE)", diag_ode),
        ]:
            main_rows.append({
                "scenario": label,
                "T_days": T,
                "beta": beta_ref,
                "gamma": gamma_ref,
                "beta_S0_minus_gamma": round(growth_init, 4),
                "S_end": round(float(sol_colloc[0, -1]), 4),
                "N_data": len(t_data),
                "N_colloc": N_COLLOC,
                "L_data": l_data,
                "L_phys": l_phys,
                "rmse_I": rmse_I,
                "rmse_SR": rmse_SR,
                "matrix": mat_name,
                "lam_min": d["lam_min"],
                "lam_max": d["lam_max"],
                "kappa": d["kappa"],
                "rank_tau": d["rank_tau"],
                "log10_det": d["log10_det"],
            })

        # Collect damping sensitivity rows
        for eps in EPS_GRID:
            d_eps = spectral_diagnostics(H_red_map[eps])
            damping_rows.append({
                "scenario": label,
                "T_days": T,
                "eps": eps,
                "lam_min": d_eps["lam_min"],
                "lam_max": d_eps["lam_max"],
                "kappa": d_eps["kappa"],
                "rank_tau": d_eps["rank_tau"],
                "log10_det": d_eps["log10_det"],
            })

    # Save CSV files
    main_csv = OUT_DIR / "exp1_schur_table.csv"
    with open(main_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(main_rows[0].keys()))
        writer.writeheader()
        writer.writerows(main_rows)

    damp_csv = OUT_DIR / "exp1_damping_sensitivity.csv"
    with open(damp_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(damping_rows[0].keys()))
        writer.writeheader()
        writer.writerows(damping_rows)

    # Save runtime metadata
    meta = {
        "script": "exp1_schur_table.py",
        "seed": SEED,
        "device": str(device),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "hidden_dim": HIDDEN_DIM,
        "num_hidden": NUM_HIDDEN,
        "adam_iters": ADAM_ITERS,
        "adam_lr": ADAM_LR,
        "lbfgs_max_iter": LBFGS_MAX_ITER,
        "n_colloc": N_COLLOC,
        "obs_step_days": OBS_STEP,
        "tau_rank": TAU_RANK,
        "default_eps": DEFAULT_EPS,
        "wall_time_sec": round(time.time() - t_start, 2),
    }
    with open(OUT_DIR / "exp1_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Print formatted console summary table
    print("\n" + "=" * 112)
    print(f"MAIN SPECTRAL VERIFICATION TABLE (eps = {DEFAULT_EPS:.0e}, tau = {TAU_RANK:.0e}, w_data = w_phys = 1.0)")
    print("=" * 112)
    print(
        f"{'Scenario':<22} {'Matrix':<30} {'lam_min':>11} {'lam_max':>11} "
        f"{'kappa':>12} {'rank':>5} {'log10_det':>10}"
    )
    print("-" * 112)
    for r in main_rows:
        print(
            f"{r['scenario']:<22} {r['matrix']:<30} {r['lam_min']:11.3e} {r['lam_max']:11.3e} "
            f"{r['kappa']:12.2f} {r['rank_tau']:5d} {r['log10_det']:10.2f}"
        )
    print("=" * 112)

    # Print damping sensitivity table
    print("\nDAMPING SENSITIVITY FOR H_red(eps):")
    print("-" * 92)
    print(f"{'Scenario':<22} {'eps':>9} {'lam_min':>11} {'lam_max':>11} {'kappa':>12} {'rank':>5} {'log10_det':>10}")
    print("-" * 92)
    for r in damping_rows:
        print(
            f"{r['scenario']:<22} {r['eps']:9.1e} {r['lam_min']:11.3e} {r['lam_max']:11.3e} "
            f"{r['kappa']:12.2f} {r['rank_tau']:5d} {r['log10_det']:10.2f}"
        )
    print("-" * 92)
    print(f"\nSaved: {main_csv}, {damp_csv}, and {OUT_DIR / 'exp1_metadata.json'}")
    print(f"Total elapsed time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_experiment()