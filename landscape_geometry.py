"""
Experiment 1 (Part 1): Loss Landscape Geometry & Cumulative Spectral Diagnostics.

Directly validates Section 3.2 and Appendix A.3 on the main SIR benchmark
(beta = 0.3, gamma = 0.1, r = 0.2, y0 = [0.99, 0.01, 0.00]) over the early
pre-peak horizon [0, 15] days:

Top row — 2D loss surfaces over (beta, gamma) at T = 15 days:
  (a) Fixed-state single-equation physics loss (f_I only) -> ill-conditioned valley.
  (b) Fixed-state full three-residual physics loss (f_S, f_I, f_R) -> well-conditioned (kappa ~ 3).
  (c) State-adapted (ODE-profiled) data loss on I(t) -> restores ill-conditioned valley.

Bottom row — Cumulative spectral diagnostics over t in [1, 15] days directly below each surface:
  (d)-(f) Cumulative eigenvalues lambda_max(t) and lambda_min(t), shaded spread (log10 kappa),
          hatched Rank-1 noise floor (lambda <= tau * lambda_max), a 1D binary rank status bar
          (rank_tau in {1, 2}), and exact T = 15d readout (kappa, log10 det, rank_tau).

Outputs:
  figures/fig2_loss_landscape.pdf
  figures/fig2_loss_landscape.png
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

# ==============================================================================
# 1. Configuration & Publication Styling
# ==============================================================================
BETA_TRUE = 0.30
GAMMA_TRUE = 0.10
R_TRUE = BETA_TRUE - GAMMA_TRUE  # Net growth rate = 0.20
Y0 = np.array([0.99, 0.01, 0.00])

T_MAX = 15.0         # Early pre-peak horizon (exponential onset -> onset of depletion)
T_MIN_DIAG = 1.0     # Start cumulative spectral diagnostics at day 1
N_POINTS = 151       # Uniform collocation / observation grid (dt = 0.1 day)
GRID_SIZE = 100      # 100 x 100 parameter sweep for smooth contours
BETA_BOUNDS = (0.10, 0.60)
GAMMA_BOUNDS = (0.00, 0.35)
TAU_RANK = 1e-6

OUT_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "pdf.fonttype": 42,   # Editable TrueType text in vector PDF
    "ps.fonttype": 42,
})


# ==============================================================================
# 2. SIR Dynamics & Exact Forward Sensitivity ODEs
# ==============================================================================
def sir_rhs(t, y, beta, gamma):
    S, I, R = y
    return [-beta * S * I, beta * S * I - gamma * I, gamma * I]


def sir_with_sensitivities(t, z, beta, gamma):
    """
    Integrates state u = (S, I, R) together with exact forward sensitivities
    du/dbeta = (Sb, Ib, Rb) and du/dgamma = (Sg, Ig, Rg).
    """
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

    return [dS, dI, dR, dSb, dIb, dRb, dSg, dIg, dRg]


def rk4_integrate(rhs, t_eval, y0, args=()):
    """Fixed-step classical 4th-order Runge-Kutta matching Section 4."""
    y = np.zeros((len(y0), len(t_eval)), dtype=np.float64)
    y[:, 0] = y0
    for k in range(len(t_eval) - 1):
        t = t_eval[k]
        dt = t_eval[k + 1] - t
        yk = y[:, k]
        k1 = np.asarray(rhs(t, yk, *args))
        k2 = np.asarray(rhs(t + 0.5 * dt, yk + 0.5 * dt * k1, *args))
        k3 = np.asarray(rhs(t + 0.5 * dt, yk + 0.5 * dt * k2, *args))
        k4 = np.asarray(rhs(t + dt, yk + dt * k3, *args))
        y[:, k + 1] = yk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def spectral_diagnostics(H, tau=TAU_RANK):
    """Compute the five spectral diagnostics defined in Section 3.2."""
    eigvals = np.linalg.eigvalsh(H)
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
# 3. Compute Reference Solution, Exact Curvature Series, and 2D Surfaces
# ==============================================================================
def compute_landscapes():
    t_eval = np.linspace(0.0, T_MAX, N_POINTS)

    # Reference trajectory and exact forward sensitivities via RK4
    z0 = np.concatenate([Y0, np.zeros(6)])
    sol_ref = rk4_integrate(sir_with_sensitivities, t_eval, z0, args=(BETA_TRUE, GAMMA_TRUE))
    S_ref, I_ref, R_ref = sol_ref[0], sol_ref[1], sol_ref[2]
    Ib_ref, Ig_ref = sol_ref[4], sol_ref[7]

    # Exact time derivatives along reference trajectory
    dS_ref = -BETA_TRUE * S_ref * I_ref
    dI_ref = BETA_TRUE * S_ref * I_ref - GAMMA_TRUE * I_ref
    dR_ref = GAMMA_TRUE * I_ref
    SI = S_ref * I_ref

    # Cumulative spectral diagnostics over t in [T_MIN_DIAG, T_MAX] (empirical MSE 2/n scaling)
    case_names = [
        "Fixed-state (f_I only)",
        "Fixed-state (f_S, f_I, f_R)",
        "Profiled data loss (ODE)",
    ]
    start_idx = int(np.searchsorted(t_eval, T_MIN_DIAG))
    t_diag = t_eval[start_idx:]
    series = {
        name: {k: np.zeros(len(t_diag)) for k in ("lam_min", "lam_max", "kappa", "rank_tau", "log10_det")}
        for name in case_names
    }

    for pos, end_idx in enumerate(range(start_idx, N_POINTS)):
        n = end_idx + 1
        a = np.mean(SI[:n] ** 2)
        b = np.mean(I_ref[:n] ** 2)
        c = np.mean(S_ref[:n] * (I_ref[:n] ** 2))

        H_fI_fixed = 2.0 * np.array([[a, -c], [-c, b]])
        H_full_fixed = 2.0 * np.array([[2.0 * a, -c], [-c, 2.0 * b]])

        J_I_rho = np.column_stack([Ib_ref[:n], Ig_ref[:n]])
        H_ode_profiled = (2.0 / n) * (J_I_rho.T @ J_I_rho)

        for name, H in zip(case_names, (H_fI_fixed, H_full_fixed, H_ode_profiled)):
            d = spectral_diagnostics(H)
            for key, val in d.items():
                series[name][key][pos] = val

    # Terminal diagnostics at T = T_MAX
    diagnostics = {
        name: {k: series[name][k][-1] for k in series[name]}
        for name in case_names
    }

    # Parameter grid
    beta_vals = np.linspace(*BETA_BOUNDS, GRID_SIZE)
    gamma_vals = np.linspace(*GAMMA_BOUNDS, GRID_SIZE)
    B, G = np.meshgrid(beta_vals, gamma_vals)

    # Panel (a) & (b): Vectorized fixed-state physics losses
    # Broadcast shapes: (GRID_SIZE, GRID_SIZE, N_POINTS)
    f_S = dS_ref[None, None, :] + B[:, :, None] * SI[None, None, :]
    f_I = dI_ref[None, None, :] - B[:, :, None] * SI[None, None, :] + G[:, :, None] * I_ref[None, None, :]
    f_R = dR_ref[None, None, :] - G[:, :, None] * I_ref[None, None, :]

    loss_phys_fI = np.mean(f_I ** 2, axis=-1)
    loss_phys_full = np.mean(f_S ** 2 + f_I ** 2 + f_R ** 2, axis=-1)

    # Panel (c): State-adapted (ODE-profiled) data loss on I(t)
    loss_data_prof = np.zeros_like(B)
    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):
            sol_test = solve_ivp(
                sir_rhs,
                (0.0, T_MAX),
                Y0,
                args=(B[i, j], G[i, j]),
                t_eval=t_eval,
                method="RK45",
                rtol=1e-9,
                atol=1e-11,
            )
            loss_data_prof[i, j] = np.mean((sol_test.y[1] - I_ref) ** 2)

    return (
        B, G, beta_vals,
        [loss_phys_fI, loss_phys_full, loss_data_prof],
        diagnostics, t_diag, series, (S_ref[-1], I_ref[-1]),
    )


# ==============================================================================
# 4. Plot Publication Figure
# ==============================================================================
def plot_figure():
    B, G, beta_vals, landscapes, diagnostics, t_diag, series, (S_end, I_end) = compute_landscapes()
    case_names = list(diagnostics.keys())

    # Print exact quantitative diagnostics for Section 5.1 text / Table
    print(f"Reference SIR: beta={BETA_TRUE}, gamma={GAMMA_TRUE}, T={T_MAX}d "
          f"(S(T)={S_end:.4f}, I(T)={I_end:.4f}, N={N_POINTS}, tau={TAU_RANK:.0e})")
    print("-" * 96)
    print(f"{'Surface':<28} {'lam_min':>10} {'lam_max':>10} {'kappa':>10} {'rank':>5} {'log10_det':>10} {'t_rank2':>10}")
    print("-" * 96)
    for name in case_names:
        d = diagnostics[name]
        r2_idx = np.where(series[name]["rank_tau"] >= 2)[0]
        t_r2_str = f"{t_diag[r2_idx[0]]:.1f}d" if len(r2_idx) > 0 else f">{T_MAX:.1f}d"
        print(
            f"{name:<28} {d['lam_min']:10.3e} {d['lam_max']:10.3e} "
            f"{d['kappa']:10.2f} {int(d['rank_tau']):5d} {d['log10_det']:10.2f} {t_r2_str:>10}"
        )
    print("-" * 96)

    # Shared log10 scale clamped to a clean floor so exact zeros don't distort range
    eps = 1e-8
    log_surfaces = [np.log10(np.maximum(L, eps)) for L in landscapes]
    vmin = -8.0
    vmax = float(np.ceil(max(arr.max() for arr in log_surfaces) * 2) / 2)
    levels = np.linspace(vmin, vmax, 25)

    # Shared log10 y-limits for Row 2 (eigenvalues)
    all_lmax = max(series[n]["lam_max"].max() for n in case_names)
    all_lmin = min(
        min(series[n]["lam_min"].min(), (TAU_RANK * series[n]["lam_max"]).min())
        for n in case_names
    )
    y_top = 10.0 ** (np.ceil(np.log10(all_lmax)) + 0.5)
    y_bot = max(1e-13, 10.0 ** (np.floor(np.log10(max(all_lmin, 1e-13))) - 0.5))

    # Colorblind-safe palette (Okabe-Ito) for Row 2
    COL_LMAX = "#1B2A4A"     # Deep navy
    COL_LMIN = "#0072B2"     # Strong blue
    COL_SPREAD = "#56B4E9"   # Soft sky blue (kappa spread)
    COL_FLOOR = "#D55E00"    # Vermilion (rank-1 floor & rank=1 bar)
    COL_RANK2 = "#009E73"    # Bluish green (rank=2 bar)

    fig = plt.figure(figsize=(15.5, 8.8), dpi=300)
    outer_gs = gridspec.GridSpec(
        2, 1, height_ratios=[1.15, 1.0], hspace=0.35,
        left=0.065, right=0.92, bottom=0.095, top=0.89,
    )

    # --------------------------------------------------------------------------
    # Row 1: 2D Loss Landscape Contours
    # --------------------------------------------------------------------------
    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 4, subplot_spec=outer_gs[0], width_ratios=[1, 1, 1, 0.045], wspace=0.14
    )
    panel_titles = [
        r"(a) Fixed-State $\mathcal{L}_{\mathrm{phys}}^{(f_I)}$ ($f_I$ only)",
        r"(b) Fixed-State $\mathcal{L}_{\mathrm{phys}}$ ($f_S, f_I, f_R$)",
        r"(c) Profiled $\mathcal{L}_{\mathrm{data}}^{\mathrm{prof}}$ (State-Adapted)",
    ]

    valley_handle = None
    truth_handle = None
    cf = None

    for idx in range(3):
        ax = fig.add_subplot(gs_top[idx])
        cf = ax.contourf(
            B, G, log_surfaces[idx],
            levels=levels, cmap="magma_r", vmin=vmin, vmax=vmax, extend="both",
        )
        # Subtle white contour lines for grayscale readability
        ax.contour(
            B, G, log_surfaces[idx],
            levels=levels[::2], colors="white", linewidths=0.45, alpha=0.30,
        )

        # Equal net growth rate line: beta - gamma = r_true
        valley_handle, = ax.plot(
            beta_vals, beta_vals - R_TRUE,
            color="#E0E0E0", linestyle="--", linewidth=2.2, alpha=0.85,
            label=rf"$\beta - \gamma = {R_TRUE:.1f}$ (constant net growth rate)",
        )

        # Ground truth marker
        truth_handle, = ax.plot(
            BETA_TRUE, GAMMA_TRUE,
            marker="*", color="#00E5FF", markersize=16,
            markeredgecolor="black", markeredgewidth=1.0, linestyle="None",
            label=rf"Reference ($\beta = {BETA_TRUE:.1f},\,\gamma = {GAMMA_TRUE:.1f}$)",
        )

        ax.set_title(panel_titles[idx], pad=10)
        ax.set_xlabel(r"Transmission Rate ($\beta$)")
        if idx == 0:
            ax.set_ylabel(r"Recovery Rate ($\gamma$)")
        else:
            ax.set_yticklabels([])

        ax.set_xlim(*BETA_BOUNDS)
        ax.set_ylim(*GAMMA_BOUNDS)

    # Shared colorbar
    cax = fig.add_subplot(gs_top[3])
    cb = fig.colorbar(cf, cax=cax, format="%.1f")
    cb.set_label(r"$\log_{10}(\mathrm{Loss})$", labelpad=8)

    # Clean top legend without tight_layout conflicts
    fig.legend(
        handles=[valley_handle, truth_handle],
        loc="upper center", bbox_to_anchor=(0.48, 0.985),
        ncol=2, frameon=True, facecolor="#24104F", edgecolor="none",
        labelcolor="white", handlelength=2.4,
    )

    # --------------------------------------------------------------------------
    # Row 2: Cumulative Eigenvalues + Rank-1 Floor + 1D Rank Status Bar
    # --------------------------------------------------------------------------
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        2, 4, subplot_spec=outer_gs[1],
        width_ratios=[1, 1, 1, 0.045],
        height_ratios=[1.0, 0.14],
        wspace=0.14, hspace=0.06,
    )
    bot_titles = [
        r"(d) Spectrum of $H_{\rho\rho}^{(f_I)}$ ($f_I$ only)",
        r"(e) Spectrum of $H_{\rho\rho}^{\mathrm{phys}}$ ($f_S, f_I, f_R$)",
        r"(f) Spectrum of $H_{\rho\rho}^{\mathrm{ODE}}$ (Profiled)",
    ]

    for idx, name in enumerate(case_names):
        s = series[name]
        lmax = s["lam_max"]
        lmin = np.maximum(s["lam_min"], y_bot)
        thresh = TAU_RANK * lmax
        rank_arr = s["rank_tau"]

        # Main 1D eigenvalue accumulation panel
        ax = fig.add_subplot(gs_bot[0, idx])
        ax.set_yscale("log")

        # 1) Hatched Rank-1 noise floor: lambda <= tau * lambda_max
        ax.fill_between(
            t_diag, y_bot, thresh,
            facecolor=COL_FLOOR, alpha=0.13, edgecolor=COL_FLOOR,
            hatch="///", linewidth=0.0, zorder=1,
        )
        ax.plot(t_diag, thresh, color=COL_FLOOR, linestyle=":", linewidth=1.4, zorder=2)

        # 2) Shaded condition-number spread (vertical gap = log10 kappa)
        ax.fill_between(t_diag, lmin, lmax, color=COL_SPREAD, alpha=0.22, zorder=2)

        # 3) Eigenvalue trajectories
        ax.plot(t_diag, lmax, color=COL_LMAX, linewidth=2.2, zorder=4)
        ax.plot(t_diag, lmin, color=COL_LMIN, linewidth=2.2, zorder=4)

        # Mark rank-1 -> rank-2 transition day if it occurs inside (T_MIN_DIAG, T_MAX]
        r2_idx = np.where(rank_arr >= 2)[0]
        if len(r2_idx) > 0 and r2_idx[0] > 0:
            t_cross = t_diag[r2_idx[0]]
            ax.axvline(t_cross, color="#444444", linestyle="--", linewidth=1.1, alpha=0.75, zorder=3)
            # Place transition label near top so it never overlaps the bottom-right readout box
            ha_align = "right" if t_cross >= 10.0 else "left"
            x_offset = -0.25 if t_cross >= 10.0 else 0.25
            ax.text(
                t_cross + x_offset, y_top / 3.5, rf"$t^* = {t_cross:.1f}\,\mathrm{{d}}$",
                fontsize=9.8, color="#222222", va="top", ha=ha_align,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.80, edgecolor="none"),
                zorder=5,
            )

        # Quantitative readout box at T = 15 days (kappa, log10 det, rank_tau)
        k_end = diagnostics[name]["kappa"]
        k_str = f"{k_end:.2f}" if k_end < 100 else f"{k_end:,.0f}"
        det_str = f"{diagnostics[name]['log10_det']:.2f}"
        rk_end = int(diagnostics[name]["rank_tau"])
        readout = (
            rf"$T = {int(T_MAX)}\,\mathrm{{d}}$:" + "\n"
            + rf"$\kappa = {k_str}$" + "\n"
            + rf"$\log_{{10}}\det = {det_str}$" + "\n"
            + rf"$\mathrm{{rank}}_{{\tau}} = {rk_end}$"
        )
        ax.text(
            0.97, 0.06, readout,
            transform=ax.transAxes, va="bottom", ha="right",
            fontsize=9.5, color="#111111",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", alpha=0.92, edgecolor="#BBBBBB", lw=0.8),
            zorder=5,
        )

        ax.set_title(bot_titles[idx], pad=8)
        ax.set_xlim(T_MIN_DIAG, T_MAX)
        ax.set_ylim(y_bot, y_top)
        ax.grid(True, which="major", linestyle=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticklabels([])  # X-tick labels live on the rank strip directly below
        if idx == 0:
            ax.set_ylabel(r"Eigenvalues ($\lambda_{\max}, \lambda_{\min}$)")
        else:
            ax.set_yticklabels([])

        # Slim 1D Rank Status Bar directly beneath the eigenvalue plot
        ax_bar = fig.add_subplot(gs_bot[1, idx])
        dt_step = t_diag[1] - t_diag[0]

        is_rank2 = (rank_arr >= 2)
        seg_start = 0
        for j in range(1, len(t_diag) + 1):
            if j == len(t_diag) or is_rank2[j] != is_rank2[seg_start]:
                x0 = t_diag[seg_start] - (0.5 * dt_step if seg_start > 0 else 0.0)
                x1 = t_diag[j - 1] + (0.5 * dt_step if j < len(t_diag) else 0.0)
                if is_rank2[seg_start]:
                    ax_bar.axvspan(x0, x1, color=COL_RANK2, alpha=0.85, lw=0)
                else:
                    ax_bar.axvspan(
                        x0, x1, facecolor=COL_FLOOR, alpha=0.75,
                        edgecolor="white", hatch="///", lw=0,
                    )
                if (x1 - x0) >= 2.2:
                    lbl = "Rank 2" if is_rank2[seg_start] else "Rank 1"
                    ax_bar.text(
                        0.5 * (x0 + x1), 0.5, lbl,
                        ha="center", va="center", fontsize=9.0,
                        fontweight="bold", color="white",
                    )
                seg_start = j

        ax_bar.set_xlim(T_MIN_DIAG, T_MAX)
        ax_bar.set_ylim(0.0, 1.0)
        ax_bar.set_yticks([])
        ax_bar.set_xlabel(r"Observation Horizon $t$ (days)")
        if idx == 0:
            ax_bar.set_ylabel(r"$\mathrm{rank}_\tau$", rotation=0, labelpad=20, va="center", fontsize=11)
        for sp in ("top", "right", "left"):
            ax_bar.spines[sp].set_visible(False)

    # Bottom shared legend for Row 2
    bot_handles = [
        Line2D([0], [0], color=COL_LMAX, lw=2.2, label=r"$\lambda_{\max}(t)$"),
        Line2D([0], [0], color=COL_LMIN, lw=2.2, label=r"$\lambda_{\min}(t)$"),
        Patch(facecolor=COL_SPREAD, alpha=0.30, label=r"Condition spread ($\log_{10}\kappa$)"),
        Patch(facecolor=COL_FLOOR, alpha=0.22, edgecolor=COL_FLOOR, hatch="///",
            label=rf"Rank-1 floor ($\lambda \leq \tau\lambda_{{\max}},\,\tau = 10^{{-6}}$)"),
        Patch(facecolor=COL_RANK2, alpha=0.85, label=r"$\mathrm{rank}_\tau = 2$"),
    ]
    fig.legend(
        handles=bot_handles, loc="lower center", bbox_to_anchor=(0.48, 0.005),
        ncol=5, frameon=False, columnspacing=1.2, handletextpad=0.5,
    )

    pdf_path = OUT_DIR / "fig2_loss_landscape.pdf"
    png_path = OUT_DIR / "fig2_loss_landscape.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {pdf_path} and {png_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_figure()