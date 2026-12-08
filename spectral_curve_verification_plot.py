"""
Experiment 1 (Part 2) Visualization: Trained-PINN Schur Complement Verification.

Reads the saved CSV outputs from exp1_schur_table.py (no retraining required):
  - results/exp1_schur_table.csv
  - results/exp1_damping_sensitivity.csv

Produces a clean, overlap-free 1-row x 2-column publication figure:
  (a) Grouped log10 columns of condition number kappa (anchored at kappa = 1)
      comparing Fixed-Weight PINN (H_phys), Trained PINN Schur Complement
      (H_red at converged eps = 1e-10), and Classical ODE Fisher (H_ODE),
      with the numerical Rank-1 regime (kappa >= 1/tau = 10^6) shaded.
  (b) Grouped spectral range intervals [lam_min, lam_max] on a shared log10
      curvature axis, with its marker legend positioned cleanly underneath.

Outputs:
  figures/exp1_schur_verification.pdf
  figures/exp1_schur_verification.png
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ==============================================================================
# 1. Configuration & Publication Styling
# ==============================================================================
MAIN_CSV = Path("results/exp1_schur_table.csv")
DAMP_CSV = Path("results/exp1_damping_sensitivity.csv")
OUT_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_EPS = 1e-10   # Converged damping level verified in exp1_damping_sensitivity.csv
TAU_RANK = 1e-6      # Rank-1 cutoff at kappa = 1 / tau = 10^6

SCENARIO_ORDER = [
    "Epidemic (T=3d)",
    "Epidemic (T=7d)",
    "Epidemic (T=15d)",
    "Epidemic (T=30d)",
    "Sub-threshold (T=15d)",
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ==============================================================================
# 2. Load Saved CSV Data
# ==============================================================================
def load_experiment_data(main_csv=MAIN_CSV, damp_csv=DAMP_CSV, target_eps=TARGET_EPS):
    if not main_csv.exists() or not damp_csv.exists():
        raise FileNotFoundError(
            f"Expected {main_csv} and {damp_csv}. Run exp1_schur_table.py first."
        )

    data = {sc: {} for sc in SCENARIO_ORDER}
    s_end_map = {}

    with open(main_csv, "r", newline="") as f:
        for row in csv.DictReader(f):
            sc = row["scenario"]
            if sc not in data:
                continue
            s_end_map[sc] = float(row["S_end"])
            mat = row["matrix"]
            entry = {
                "lam_min": float(row["lam_min"]),
                "lam_max": float(row["lam_max"]),
                "kappa": float(row["kappa"]),
                "rank_tau": int(float(row["rank_tau"])),
                "log10_det": float(row["log10_det"]),
            }
            if "H_phys" in mat:
                data[sc]["phys"] = entry
            elif "H_ODE" in mat:
                data[sc]["ode"] = entry

    with open(damp_csv, "r", newline="") as f:
        for row in csv.DictReader(f):
            sc = row["scenario"]
            eps = float(row["eps"])
            # atol=0.0 is essential so 1e-8 does not match 1e-10 under default atol=1e-8
            if sc in data and np.isclose(eps, target_eps, rtol=1e-3, atol=0.0):
                data[sc]["red"] = {
                    "lam_min": float(row["lam_min"]),
                    "lam_max": float(row["lam_max"]),
                    "kappa": float(row["kappa"]),
                    "rank_tau": int(float(row["rank_tau"])),
                    "log10_det": float(row["log10_det"]),
                }

    for sc in SCENARIO_ORDER:
        for key in ("phys", "red", "ode"):
            if key not in data[sc]:
                raise ValueError(f"Missing '{key}' metrics for scenario '{sc}'.")

    return data, s_end_map


# ==============================================================================
# 3. Plot 1x2 Publication Figure
# ==============================================================================
def plot_schur_verification():
    data, s_end_map = load_experiment_data()

    # Colorblind-safe Okabe-Ito palette + hatching for grayscale clarity
    COL_PHYS = "#009E73"   # Bluish green (Fixed-weight PINN H_phys)
    COL_RED = "#0072B2"    # Strong blue  (Trained PINN Schur H_red)
    COL_ODE = "#D55E00"    # Vermilion    (Classical ODE Fisher H_ODE)

    series_cfg = [
        ("phys", COL_PHYS, "",    r"PINN Fixed-Weight ($H_{\rho\rho}^{\mathrm{phys}}$)"),
        ("red",  COL_RED,  "///", rf"PINN Schur ($H_{{\rho\rho}}^{{\mathrm{{red}}}}$, $\varepsilon=10^{{-10}}$)"),
        ("ode",  COL_ODE,  "...", r"Classical ODE ($H_{\rho\rho}^{\mathrm{ODE}}$)"),
    ]

    # Uniform 2-line x-axis labels across all 5 groups
    x_labels = [
        f"T = 3 d\n(S={s_end_map['Epidemic (T=3d)']:.2f})",
        f"T = 7 d\n(S={s_end_map['Epidemic (T=7d)']:.2f})",
        f"T = 15 d\n(S={s_end_map['Epidemic (T=15d)']:.2f})",
        f"T = 30 d\n(S={s_end_map['Epidemic (T=30d)']:.2f})",
        f"Sub-thr. 15 d\n(S={s_end_map['Sub-threshold (T=15d)']:.2f})",
    ]

    x_pos = np.array([0.0, 1.0, 2.0, 3.0, 4.25])
    sep_x = 3.625
    bar_w = 0.25
    offsets = [-bar_w, 0.0, bar_w]

    fig = plt.figure(figsize=(14.4, 5.4), dpi=300)
    gs = gridspec.GridSpec(1, 2, wspace=0.22, left=0.065, right=0.985, bottom=0.22, top=0.81)

    # --------------------------------------------------------------------------
    # Panel (a): Grouped Log-Scale Columns of Condition Number kappa (base = 1)
    # --------------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0])
    ax1.set_yscale("log")

    # Subtle background tint for sub-threshold regime
    ax1.axvspan(sep_x, x_pos[-1] + 0.55, color="#F2F3F6", zorder=0)
    ax1.axvline(sep_x, color="#888888", linestyle="--", linewidth=1.0, zorder=1)

    # Rank-1 cutoff line and faint shaded regime (kappa >= 1 / tau = 10^6)
    rank1_kappa = 1.0 / TAU_RANK
    y1_top = 4.5e7
    ax1.axhspan(rank1_kappa, y1_top, facecolor="#B00020", alpha=0.06, zorder=0)
    ax1.axhline(rank1_kappa, color="#B00020", linestyle="--", linewidth=1.3, zorder=2)
    ax1.text(
        2.45, rank1_kappa * 1.30,
        r"$\mathrm{rank}_\tau = 1$ regime ($\kappa \geq 10^6$)",
        fontsize=9.3, color="#B00020", va="bottom", ha="center", zorder=5,
    )

    for (key, col, hatch, _), dx in zip(series_cfg, offsets):
        kappas = [data[sc][key]["kappa"] for sc in SCENARIO_ORDER]

        ax1.bar(
            x_pos + dx,
            [k - 1.0 for k in kappas],
            width=bar_w * 0.92,
            bottom=1.0,
            facecolor=col,
            edgecolor="white" if hatch else "#222222",
            hatch=hatch,
            linewidth=0.6,
            alpha=0.90,
            zorder=3,
        )
        if hatch:
            ax1.bar(
                x_pos + dx,
                [k - 1.0 for k in kappas],
                width=bar_w * 0.92,
                bottom=1.0,
                facecolor="none",
                edgecolor="#222222",
                linewidth=0.6,
                zorder=4,
            )

    ax1.set_title(r"(a) Condition Number $\kappa = \lambda_{\max}/\lambda_{\min}$", pad=10)
    ax1.set_ylabel(r"Condition Number ($\kappa$)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlim(x_pos[0] - 0.50, x_pos[-1] + 0.55)
    ax1.set_ylim(1.0, y1_top)
    ax1.grid(True, axis="y", which="major", linestyle=":", alpha=0.45, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax1.text(1.5, 2.7e7, r"Epidemic Wave ($\beta S_0 - \gamma > 0$)",
             ha="center", va="top", fontsize=9.3, color="#444444", style="italic")
    ax1.text(x_pos[-1], 2.7e7, r"$\beta S_0 - \gamma < 0$",
             ha="center", va="top", fontsize=9.1, color="#444444", style="italic")

    # --------------------------------------------------------------------------
    # Panel (b): Grouped Spectral Range Intervals [lam_min, lam_max]
    # --------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[1])
    ax2.set_yscale("log")

    ax2.axvspan(sep_x, x_pos[-1] + 0.55, color="#F2F3F6", zorder=0)
    ax2.axvline(sep_x, color="#888888", linestyle="--", linewidth=1.0, zorder=1)

    for (key, col, _, _), dx in zip(series_cfg, offsets):
        lmins = np.array([data[sc][key]["lam_min"] for sc in SCENARIO_ORDER])
        lmaxs = np.array([data[sc][key]["lam_max"] for sc in SCENARIO_ORDER])
        xs = x_pos + dx

        # Vertical range stems connecting lam_min to lam_max (length = log10 kappa)
        ax2.vlines(xs, lmins, lmaxs, color=col, linewidth=3.0, alpha=0.88, zorder=3)

        # lam_max: open square with white fill
        ax2.scatter(
            xs, lmaxs, marker="s", s=46,
            facecolor="white", edgecolor=col, linewidths=1.8, zorder=4,
        )
        # lam_min: filled circle with dark rim
        ax2.scatter(
            xs, lmins, marker="o", s=50,
            facecolor=col, edgecolor="#111111", linewidths=0.7, zorder=5,
        )

    ax2.set_title(r"(b) Spectral Range $[\lambda_{\min}, \lambda_{\max}]$ (Curvature Scale)", pad=10)
    ax2.set_ylabel(r"Eigenvalues ($\lambda_{\min}, \lambda_{\max}$)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlim(x_pos[0] - 0.50, x_pos[-1] + 0.55)
    ax2.set_ylim(1e-11, 2e2)
    ax2.grid(True, axis="y", which="major", linestyle=":", alpha=0.45, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.text(1.5, 9e1, r"Epidemic Wave ($\beta S_0 - \gamma > 0$)",
             ha="center", va="top", fontsize=9.3, color="#444444", style="italic")
    ax2.text(x_pos[-1], 9e1, r"$\beta S_0 - \gamma < 0$",
             ha="center", va="top", fontsize=9.1, color="#444444", style="italic")

    # Second legend placed cleanly below Panel (b)
    marker_handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white",
               markeredgecolor="#333333", markeredgewidth=1.6, markersize=6.8,
               label=r"$\lambda_{\max}$ (dominant)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#333333",
               markeredgecolor="#111111", markeredgewidth=0.7, markersize=6.8,
               label=r"$\lambda_{\min}$ (weak)"),
        Line2D([0], [0], color="#555555", lw=2.8,
               label=r"Stem $= \log_{10}\kappa$"),
    ]
    ax2.legend(
        handles=marker_handles,
        loc="upper center", bbox_to_anchor=(0.50, -0.21),
        ncol=3, frameon=True, facecolor="#F7F7FA", edgecolor="#CCCCCC",
        fontsize=9.6, columnspacing=1.2, handletextpad=0.5,
    )

    # --------------------------------------------------------------------------
    # Shared Top Legend for the Three Curvature Matrices
    # --------------------------------------------------------------------------
    top_handles = [
        Patch(facecolor=col, edgecolor="#222222", hatch=hatch, linewidth=0.7, alpha=0.90, label=lbl)
        for (_, col, hatch, lbl) in series_cfg
    ]
    fig.legend(
        handles=top_handles,
        loc="upper center", bbox_to_anchor=(0.525, 0.985),
        ncol=3, frameon=True, facecolor="#F7F7FA", edgecolor="#CCCCCC",
        columnspacing=1.6, handlelength=2.2,
    )

    pdf_path = OUT_DIR / "exp1_schur_verification.pdf"
    png_path = OUT_DIR / "exp1_schur_verification.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {pdf_path} and {png_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_schur_verification()