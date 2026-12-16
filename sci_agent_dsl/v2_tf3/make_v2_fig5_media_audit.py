"""Generate MedIA Figure 5: Selective Risk-Coverage (AURC), Component Ablation, and
Clinical IOS-CBCT Registration Jitter Stress Test (Studies 8 & 9, N=521 Unseen CBCTs).

Reads:
- results/v2_tf3/media_bestpaper_studies89.json

Writes:
- results/v2_tf3/fig_v2_media_bestpaper_audit.pdf
- results/v2_tf3/fig_v2_media_bestpaper_audit.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    res_dir = root / "results" / "v2_tf3"
    data = json.loads((res_dir / "media_bestpaper_studies89.json").read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    C_RED = "#D55E00"
    C_BLUE = "#0072B2"
    C_TEAL = "#009E73"
    C_ORANGE = "#E69F00"
    C_GREY = "#7F8C8D"

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), dpi=300, constrained_layout=True)

    # -------------------------------------------------------------------------
    # Panel A: Selective Risk-Coverage Curves (AURC) on N=521 Unseen
    # -------------------------------------------------------------------------
    ax = axes[0]
    rc = data["study8b_risk_coverage_aurc"]
    cov = [c * 100 for c in rc["Random_Ordering"]["grid_cov"]]
    ax.plot(cov, [r * 100 for r in rc["Random_Ordering"]["grid_risk"]], "--", color=C_GREY, lw=1.1, label=f"Random ({rc['Random_Ordering']['aurc']:.3f})")
    ax.plot(cov, [r * 100 for r in rc["Margin_Only"]["grid_risk"]], "-s", color=C_ORANGE, lw=1.3, ms=3.0, label=f"Margin ({rc['Margin_Only']['aurc']:.3f})")
    ax.plot(cov, [r * 100 for r in rc["Ensemble_Std_UQ"]["grid_risk"]], "-^", color=C_BLUE, lw=1.3, ms=3.2, label=f"Ens. UQ ({rc['Ensemble_Std_UQ']['aurc']:.3f})")
    ax.plot(cov, [r * 100 for r in rc["ProofSci4D_V2_Full"]["grid_risk"]], "-o", color=C_TEAL, lw=1.8, ms=3.6, label=f"V2 Full ({rc['ProofSci4D_V2_Full']['aurc']:.3f})")

    ax.set_xlabel("Coverage (% of N=521)")
    ax.set_ylabel("Selective risk / error (%)")
    ax.set_xlim(8, 102)
    ax.set_ylim(-0.5, 27.5)
    ax.legend(frameon=False, loc="lower right", title="Method (AURC)", title_fontsize=6.2)
    ax.set_title("a  Selective risk–coverage (AURC)", loc="left", fontweight="bold", pad=6)
    ax.grid(True, linestyle=":", alpha=0.4)

    # -------------------------------------------------------------------------
    # Panel B: Component-by-Component Ablation of Algorithm 1 (N=521 Unseen)
    # -------------------------------------------------------------------------
    ax = axes[1]
    abl = data["study8c_component_ablation"]
    keys = [
        ("Naive_6Donor_Consensus", "Naive\nCons."),
        ("Plus_CrownConflict_Only", "+Crown\nConfl."),
        ("Plus_HeightSupport_Only", "+Height\nSupp."),
        ("Plus_Margin_Only_1.5mm", "+Margin\n1.5mm"),
        ("ProofSci4D_V2_Strict_AllThree", "V2 All 3\n(Strict)"),
    ]
    vals = [abl[k]["fcr"] * 100 for k, _ in keys]
    labels = [lbl for _, lbl in keys]
    cols = [C_RED, C_ORANGE, "#56B4E9", C_BLUE, C_TEAL]
    x = np.arange(len(keys))
    bars = ax.bar(x, vals, width=0.58, color=cols, edgecolor="#222222", lw=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.annotate(
        r"$p=6.0\times 10^{-8}$" + "\n(0/31 FCR)",
        xy=(4, 1.3),
        xytext=(3.2, 9.5),
        ha="center",
        fontsize=6.1,
        color=C_TEAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85, connectionstyle="arc3,rad=-0.15"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.4)
    ax.set_ylabel("False certification rate (%)")
    ax.set_ylim(0, 13.5)
    ax.set_title("b  Component ablation (N=521)", loc="left", fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)

    # -------------------------------------------------------------------------
    # Panel C: Clinical IOS-CBCT Registration Jitter Stress Test
    # -------------------------------------------------------------------------
    ax = axes[2]
    jit = data["study9a_registration_jitter_stress_test"]
    sigmas = [j["sigma_mm"] for j in jit]
    n_mu = np.array([j["naive_fcr_mean"] * 100 for j in jit])
    n_sd = np.array([j["naive_fcr_sd"] * 100 for j in jit])
    v_mu = np.array([j["v2_fcr_mean"] * 100 for j in jit])
    v_sd = np.array([j["v2_fcr_sd"] * 100 for j in jit])

    ax.plot(sigmas, n_mu, "-s", color=C_RED, lw=1.7, ms=4.2, label="Naive 6-donor consensus")
    ax.fill_between(sigmas, n_mu - n_sd, n_mu + n_sd, color=C_RED, alpha=0.18)
    ax.plot(sigmas, v_mu, "-o", color=C_TEAL, lw=1.7, ms=4.2, label="ProofSci4D V2 (Strict)")
    ax.fill_between(sigmas, np.maximum(0, v_mu - v_sd), v_mu + v_sd, color=C_TEAL, alpha=0.22)

    ax.axvspan(0.15, 0.50, color="#E8F4F8", alpha=0.65, zorder=0)
    ax.text(0.325, 9.5, "Clinical\nIOS–CBCT\nrange", ha="center", va="center", fontsize=5.8, color=C_BLUE, fontweight="bold")

    ax.set_xlabel(r"3D registration jitter $\sigma$ (mm)")
    ax.set_ylabel("False certification rate (%)")
    ax.set_xlim(-0.04, 1.05)
    ax.set_ylim(-0.5, 25.0)
    ax.legend(frameon=False, loc="upper left", fontsize=6.1)
    ax.set_title("c  Registration noise robustness", loc="left", fontweight="bold", pad=6)
    ax.grid(True, linestyle=":", alpha=0.4)

    out_pdf = res_dir / "fig_v2_media_bestpaper_audit.pdf"
    out_png = res_dir / "fig_v2_media_bestpaper_audit.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
