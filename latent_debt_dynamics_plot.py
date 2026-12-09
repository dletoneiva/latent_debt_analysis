"""
Experiment 2 (Visualization): Latent Debt Dynamics and Window Sizing Impact.

Reads saved outputs from latent_debt_dynamics.py (no retraining):
  - results/exp2_latent_debt_data.npz
  - results/exp2_latent_debt_metrics.csv

Produces two publication figures:
  - figures/exp2_latent_debt.(pdf|png)
  - figures/exp2_window_impact.(pdf|png)
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ==============================================================================
# 1. Configuration & Publication Styling
# ==============================================================================
DATA_NPZ = Path("results/exp2_latent_debt_data.npz")
OUT_FIG_DIR = Path("figures")
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.labelsize": 11.5,
    "axes.titlesize": 11.8,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ==============================================================================
# 2. Load Saved Data
# ==============================================================================
def load_exp2_data(npz_path=DATA_NPZ):
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Expected {npz_path}. Run latent_debt_dynamics.py first."
        )
    with np.load(npz_path) as d:
        return {k: d[k] for k in d.files}


# ==============================================================================
# 3. Plot Figure 1: 90-Day Stitched Latent Debt & Variational Propagation
# ==============================================================================
def plot_fig1_latent_debt(data):
    palette = {
        "ref": "#111111",
        "hard_ic": "#0072B2",
        "soft_interface": "#009E73",
        "unconstrained": "#D55E00",
    }
    labels = {
        "hard_ic": r"Hard IC ($C^0$ continuous)",
        "soft_interface": "Soft Interface Penalty",
        "unconstrained": "Unconstrained Windows",
    }

    fig = plt.figure(figsize=(14.5, 7.8), dpi=300)
    gs = gridspec.GridSpec(
        2, 6,
        height_ratios=[1.05, 1.0],
        hspace=0.38, wspace=0.55,
        left=0.06, right=0.98, bottom=0.09, top=0.87,
    )

    comp_specs = [
        (0, r"(a) $S(t)$ (Susceptible, unobserved)", gs[0, 0:2]),
        (1, r"(b) $I(t)$ (Infected, observed)", gs[0, 2:4]),
        (2, r"(c) $R(t)$ (Recovered, unobserved)", gs[0, 4:6]),
    ]

    t_ref = np.asarray(data["stitch_t"], dtype=np.float64).reshape(-1)
    u_ref = np.asarray(data["stitch_u_ref"], dtype=np.float64).reshape(len(t_ref), 3)

    for c_idx, title_str, spec in comp_specs:
        ax = fig.add_subplot(spec)
        ax.axvspan(0.0, 30.0, color="#FFF4E5", alpha=0.75, zorder=0)
        for xb in [30.0, 60.0]:
            ax.axvline(xb, color="#888888", linestyle="--", linewidth=0.9, zorder=1)

        ax.plot(t_ref, u_ref[:, c_idx], color=palette["ref"], lw=2.0, ls="-",
                label=r"Reference ($\beta = 0.3$)", zorder=4)
        for mode in ["hard_ic", "soft_interface", "unconstrained"]:
            ls = "--" if mode == "hard_ic" else (":" if mode == "soft_interface" else "-.")
            u_mode = np.asarray(data[f"stitch_{mode}_u"], dtype=np.float64).reshape(len(t_ref), 3)
            ax.plot(
                t_ref,
                u_mode[:, c_idx],
                color=palette[mode], lw=1.7, ls=ls, label=labels[mode], zorder=3,
            )

        if c_idx == 0:
            ax.text(15.0, 0.94, r"$\beta = 0.5$" + "\n(biased)", ha="center", va="top",
                    fontsize=8.5, color="#8A4B08", style="italic")
            ax.text(60.0, 0.94, r"$\beta = 0.3$ restored", ha="center", va="top",
                    fontsize=8.5, color="#444444", style="italic")

        ax.set_title(title_str, pad=7)
        ax.set_xlabel("Time (days)")
        if c_idx == 0:
            ax.set_ylabel("Population Fraction")
        ax.set_xlim(0.0, 90.0)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel (d): Hard IC Boundary Latent Debt D_k vs Variational Prediction
    ax_d = fig.add_subplot(gs[1, 0:3])
    b_days = np.asarray(data["stitch_boundary_days"], dtype=np.float64).reshape(-1)
    d_ws = np.asarray(data["stitch_hard_ic_D_WS"], dtype=np.float64).reshape(-1)
    d_wlat = np.asarray(data["stitch_hard_ic_D_Wlat"], dtype=np.float64).reshape(-1)
    d_wall_key = "stitch_hard_ic_D_Wall" if "stitch_hard_ic_D_Wall" in data else "stitch_hard_ic_D_I3"
    d_wall = np.asarray(data[d_wall_key], dtype=np.float64).reshape(-1)
    d_var = np.asarray(data["stitch_hard_ic_D_var_Wlat"], dtype=np.float64).reshape(-1)

    ax_d.plot(b_days, d_ws, marker="o", ms=6.0, lw=2.0,
              color="#0072B2", label=r"$D_k$ ($W_S$: susceptible)")
    ax_d.plot(b_days, d_wlat, marker="s", ms=6.0, lw=2.0,
              color="#009E73", label=r"$D_k$ ($W_{\mathrm{lat}}$: $S, R$)")
    ax_d.plot(b_days, d_wall, marker="^", ms=6.5, lw=1.8,
              color="#CC79A7", label=r"$D_k$ ($W_{\mathrm{all}}$: all states)")
    ax_d.plot(b_days, d_var, marker="D", ms=7.5, mfc="none", mew=1.6, lw=1.6,
              ls="--", color="#111111", label=r"Variational $\|M_k \delta u_k\|_{W_{\mathrm{lat}}}$")

    ax_d.set_title("(d) Hard IC Boundary Latent Debt & Variational Propagation", pad=7)
    ax_d.set_xlabel(r"Window Boundary $t_k$ (days)")
    ax_d.set_ylabel(r"Boundary Discrepancy $D_k$")
    ax_d.set_xticks([30, 60, 90])
    ax_d.set_ylim(bottom=0.0)
    ax_d.grid(True, linestyle=":", alpha=0.45)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(loc="best", frameon=True, facecolor="white", edgecolor="#CCCCCC")

    # Panel (e): Interface Jump Across Window Boundaries (t_k in {30, 60})
    ax_e = fig.add_subplot(gs[1, 3:6])
    x_idx = np.arange(2, dtype=np.float64)
    width = 0.24

    for m_i, mode in enumerate(["hard_ic", "soft_interface", "unconstrained"]):
        jumps = np.asarray(data[f"stitch_{mode}_jumps_30_60"], dtype=np.float64).reshape(2)
        bars = ax_e.bar(
            x_idx + (m_i - 1) * width,
            jumps,
            width=width * 0.9,
            color=palette[mode],
            edgecolor="#222222",
            linewidth=0.6,
            alpha=0.88,
            label=labels[mode],
        )
        for bar, val in zip(bars, jumps):
            lbl = "0" if val < 1e-9 else (f"{val:.1e}" if val < 1e-2 else f"{val:.3f}")
            ax_e.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.008,
                lbl,
                ha="center", va="bottom", fontsize=8.0, color="#222222",
            )

    ax_e.set_title("(e) Boundary Continuity Jump Across Stitched Windows", pad=7)
    ax_e.set_xlabel("Internal Window Interface")
    ax_e.set_ylabel(r"$\|\hat{u}(t_k^+) - \hat{u}(t_k^-)\|_2$")
    ax_e.set_xticks(x_idx)
    ax_e.set_xticklabels([r"Day 30 ($\mathrm{W1}\to\mathrm{W2}$)", r"Day 60 ($\mathrm{W2}\to\mathrm{W3}$)"])
    ymax_jump = max(
        float(np.max(data[f"stitch_{m}_jumps_30_60"])) for m in ["hard_ic", "soft_interface", "unconstrained"]
    )
    ax_e.set_ylim(0.0, max(ymax_jump * 1.18, 0.05))
    ax_e.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC")

    handles, leg_labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles, leg_labels,
        loc="upper center", bbox_to_anchor=(0.52, 0.985),
        ncol=4, frameon=True, facecolor="#F7F7FA", edgecolor="#CCCCCC",
    )

    pdf_out = OUT_FIG_DIR / "exp2_latent_debt.pdf"
    png_out = OUT_FIG_DIR / "exp2_latent_debt.png"
    fig.savefig(pdf_out, bbox_inches="tight")
    fig.savefig(png_out, dpi=300, bbox_inches="tight")
    print(f"Saved: {pdf_out} and {png_out}")
    plt.close(fig)


# ==============================================================================
# 4. Plot Figure 2: Window Sizing Sweep T_w in {1, 5, 10, 15, 30} Days
# ==============================================================================
def plot_fig2_window_impact(data):
    tw_vals = np.asarray(data["sweep_T_w"], dtype=np.float64).reshape(-1)
    err_beta = np.asarray(data["sweep_mean_abs_err_beta"], dtype=np.float64).reshape(-1)
    err_gamma = np.asarray(data["sweep_mean_abs_err_gamma"], dtype=np.float64).reshape(-1)
    rmse_sr = np.asarray(data["sweep_rmse_latent_SR"], dtype=np.float64).reshape(-1)
    rmse_i = np.asarray(data["sweep_rmse_obs_I"], dtype=np.float64).reshape(-1)
    d_wlat_max = np.asarray(data["sweep_max_D_Wlat"], dtype=np.float64).reshape(-1)
    d_wlat_fin = np.asarray(data["sweep_final_D_Wlat"], dtype=np.float64).reshape(-1)

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), dpi=300)
    plt.subplots_adjust(wspace=0.28, left=0.06, right=0.98, bottom=0.16, top=0.86)

    # Panel (a): Parameter error
    ax = axes[0]
    ax.plot(tw_vals, err_beta, marker="o", ms=6.0, lw=2.0, color="#0072B2", label=r"Mean $|\hat{\beta} - \beta|$")
    ax.plot(tw_vals, err_gamma, marker="s", ms=6.0, lw=2.0, color="#D55E00", label=r"Mean $|\hat{\gamma} - \gamma|$")
    ax.set_title("(a) Parameter Error vs. Window Size", pad=8)
    ax.set_xlabel(r"Window Length $T_w$ (days)")
    ax.set_ylabel("Mean Absolute Error")
    ax.set_xticks(tw_vals)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="#CCCCCC")

    # Panel (b): Latent (S, R) RMSE vs Observed I RMSE
    ax = axes[1]
    ax.plot(tw_vals, rmse_sr, marker="o", ms=6.0, lw=2.0, color="#009E73", label=r"Latent RMSE ($\hat{S}, \hat{R}$)")
    ax.plot(tw_vals, rmse_i, marker="d", ms=6.0, lw=1.8, ls="--", color="#56B4E9", label=r"Observed RMSE ($\hat{I}$)")
    ax.set_title("(b) Latent vs. Observed Trajectory Error", pad=8)
    ax.set_xlabel(r"Window Length $T_w$ (days)")
    ax.set_ylabel("RMSE")
    ax.set_xticks(tw_vals)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="#CCCCCC")

    # Panel (c): Boundary Latent Debt D_k (hollow triangle for Peak so overlap stays visible)
    ax = axes[2]
    ax.plot(
        tw_vals, d_wlat_max,
        marker="^", ms=9.0, mfc="none", mew=1.8, lw=1.8, ls="--",
        color="#CC79A7", label=r"Peak $D_k$ ($W_{\mathrm{lat}}$)", zorder=4,
    )
    ax.plot(
        tw_vals, d_wlat_fin,
        marker="s", ms=5.5, lw=2.0,
        color="#0072B2", label=r"Final $D_k$ ($W_{\mathrm{lat}}$)", zorder=5,
    )
    ax.set_title(r"(c) Boundary Latent Debt Across $T_w$", pad=8)
    ax.set_xlabel(r"Window Length $T_w$ (days)")
    ax.set_ylabel(r"Latent Debt $D_k$ ($W_{\mathrm{lat}}$)")
    ax.set_xticks(tw_vals)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="#CCCCCC")

    pdf_out = OUT_FIG_DIR / "exp2_window_impact.pdf"
    png_out = OUT_FIG_DIR / "exp2_window_impact.png"
    fig.savefig(pdf_out, bbox_inches="tight")
    fig.savefig(png_out, dpi=300, bbox_inches="tight")
    print(f"Saved: {pdf_out} and {png_out}")
    plt.close(fig)


def main():
    data = load_exp2_data()
    plot_fig1_latent_debt(data)
    plot_fig2_window_impact(data)
    print("Experiment 2 plots completed.")


if __name__ == "__main__":
    main()