"""Generate Nature-grade Figure 4: Sample-Size Consensus Paradox in Learned 3D Generative Models (Study 6)
& Cross-Domain Wet-Lab AIDD Validation (Study 7).

Reads:
- results/v2_tf3/tf3_full527_summary.json
- results/v2_tf3/tf3_pareto_curve.json
- results/v2_tf3/tf3_learned_cvae_n521.json
- results/v2_tf3/aidd_crossdomain_validation.json

Writes:
- results/v2_tf3/fig_v2_universal_cvae_aidd.pdf
- results/v2_tf3/fig_v2_universal_cvae_aidd.png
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

    tf3 = json.loads((res_dir / "tf3_full527_summary.json").read_text(encoding="utf-8"))
    tf3_pareto = json.loads((res_dir / "tf3_pareto_curve.json").read_text(encoding="utf-8"))
    cvae = json.loads((res_dir / "tf3_learned_cvae_n521.json").read_text(encoding="utf-8"))
    aidd = json.loads((res_dir / "aidd_crossdomain_validation.json").read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.6,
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
    C_PURPLE = "#CC79A7"
    C_GREY = "#7F8C8D"

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.65), dpi=300, constrained_layout=True)

    # -------------------------------------------------------------------------
    # Panel A: Study 6 — Sample-Size Consensus Paradox in Learned Parametric 3D Gen
    # -------------------------------------------------------------------------
    ax = axes[0]
    tf3_guard_fcr = tf3["study3_evidence_recovery_unseen"]["proofsci4d_v2_decision_aware"]["false_certification_rate"] * 100.0
    tf3_naive_fcr = tf3["study3_evidence_recovery_unseen"]["naive_donor_consensus"]["false_certification_rate"] * 100.0
    labels_a = ["Post.\nMean", "Gen\nK=6", "Gen\nK=12", "Gen\nK=24", "V2\nReal-CF"]
    vals_a = [
        cvae["posterior_mean_only"]["error_rate"] * 100.0,
        cvae["naive_consensus_by_K"]["K=6"]["fcr"] * 100.0,
        cvae["naive_consensus_by_K"]["K=12"]["fcr"] * 100.0,
        cvae["naive_consensus_by_K"]["K=24"]["fcr"] * 100.0,
        tf3_guard_fcr,
    ]
    colors_a = [C_GREY, C_ORANGE, "#E06D1B", C_RED, C_TEAL]
    x_a = np.arange(len(labels_a))
    bars = ax.bar(x_a, vals_a, width=0.58, color=colors_a, edgecolor="#222222", linewidth=0.55)
    for b, v in zip(bars, vals_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    ax.annotate(
        "Paradox:\nmore K worsens FCR",
        xy=(3, vals_a[3] + 3.2),
        xytext=(1.55, 36.5),
        ha="center",
        fontsize=6.3,
        color=C_RED,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8, connectionstyle="arc3,rad=-0.12"),
    )
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("False certification / error rate (%)")
    ax.set_ylim(0, 43.0)
    ax.set_title("a  Learned 3D generator paradox (N=521)", loc="left", fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)

    # -------------------------------------------------------------------------
    # Panel B: Cross-Domain Universality (Dental 3D + BACE-1 + Lipophilicity)
    # -------------------------------------------------------------------------
    ax = axes[1]
    bace_lsso = aidd["bace1"]["modes"]["leave_same_scaffold_out"]
    lipo_lsso = aidd["lipophilicity"]["modes"]["leave_same_scaffold_out"]
    lipo_lomo = aidd["lipophilicity"]["modes"]["leave_one_molecule_out"]

    domains = ["Dental 3D\n(N=521)", "BACE-1\nLSSO\n(N=1,513)", "LogD\nLSSO\n(N=4,200)", "LogD\nLOMO\n(N=4,200)"]
    naive_vals = [
        tf3_naive_fcr,
        bace_lsso["naive_consensus"]["fcr"] * 100.0,
        lipo_lsso["naive_consensus"]["fcr"] * 100.0,
        lipo_lomo["naive_consensus"]["fcr"] * 100.0,
    ]
    guard_vals = [
        tf3_guard_fcr,
        bace_lsso["proofsci4d_v2_guarded"]["fcr"] * 100.0,
        lipo_lsso["proofsci4d_v2_guarded"]["fcr"] * 100.0,
        lipo_lomo["proofsci4d_v2_guarded"]["fcr"] * 100.0,
    ]
    p_labels = [r"$p<10^{-4}$", r"$p<10^{-13}$", r"$p<10^{-40}$", r"$p<10^{-31}$"]

    x_b = np.arange(len(domains))
    w = 0.36
    ax.bar(x_b - w / 2, naive_vals, width=w, color=C_RED, edgecolor="#222222", linewidth=0.55, label="Naive consensus")
    ax.bar(x_b + w / 2, guard_vals, width=w, color=C_TEAL, edgecolor="#222222", linewidth=0.55, label="ProofSci4D V2")
    for idx in range(len(domains)):
        top_y = max(naive_vals[idx], guard_vals[idx])
        ax.text(x_b[idx], top_y + 0.7, p_labels[idx], ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#222222")
        ax.text(x_b[idx] + w / 2 + 0.05, guard_vals[idx] + 0.3, f"{guard_vals[idx]:.1f}%", ha="center", va="bottom", fontsize=5.4, color=C_TEAL, fontweight="bold")

    ax.set_xticks(x_b)
    ax.set_xticklabels(domains, fontsize=6.6)
    ax.set_ylabel("False consensus rate (%)")
    ax.set_ylim(0, 23.5)
    ax.legend(frameon=False, loc="upper right", ncol=1)
    ax.set_title("b  Cross-domain universality (N=6,234)", loc="left", fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)

    # -------------------------------------------------------------------------
    # Panel C: Cross-Domain Decision-Aware VoI/$ Active Acquisition Curves
    # -------------------------------------------------------------------------
    ax = axes[2]
    qs_bace = [p["query_fraction"] * 100 for p in bace_lsso["voi_pareto"]]
    voi_bace = [p["voi_overall_error"] * 100 for p in bace_lsso["voi_pareto"]]
    rnd_bace = [p["random_overall_error"] * 100 for p in bace_lsso["voi_pareto"]]

    qs_lipo = [p["query_fraction"] * 100 for p in lipo_lsso["voi_pareto"]]
    voi_lipo = [p["voi_overall_error"] * 100 for p in lipo_lsso["voi_pareto"]]
    rnd_lipo = [p["random_overall_error"] * 100 for p in lipo_lsso["voi_pareto"]]

    # ToothFairy3 Pareto curve
    qs_tf3 = [b for b in tf3_pareto["budgets_pct"] if b <= 50.1]
    k_tf3 = len(qs_tf3)
    voi_tf3 = tf3_pareto["voi_overall_err_pct"][:k_tf3]
    rnd_tf3 = tf3_pareto["random_overall_err_pct"][:k_tf3]
    ax.plot(qs_tf3, voi_tf3, "-^", color=C_TEAL, lw=1.6, ms=3.5, label="Dental 3D VoI")
    ax.plot(qs_tf3, rnd_tf3, "--", color=C_TEAL, lw=0.85, alpha=0.55)

    ax.plot(qs_bace, voi_bace, "-o", color=C_PURPLE, lw=1.6, ms=3.5, label="BACE-1 VoI")
    ax.plot(qs_bace, rnd_bace, "--", color=C_PURPLE, lw=0.85, alpha=0.55, label="Random (dashed)")
    ax.plot(qs_lipo, voi_lipo, "-s", color=C_BLUE, lw=1.6, ms=3.5, label="LogD VoI")
    ax.plot(qs_lipo, rnd_lipo, "--", color=C_BLUE, lw=0.85, alpha=0.55)

    ax.set_xlabel("Unanimous cases queried (%)")
    ax.set_ylabel("Residual false consensus (%)")
    ax.set_xlim(-2, 52)
    ax.set_ylim(0, 21.0)
    ax.legend(frameon=False, loc="upper right", fontsize=6.2, ncol=1)
    ax.set_title("c  Cross-domain VoI/$ Pareto curves", loc="left", fontweight="bold", pad=6)
    ax.grid(True, linestyle=":", alpha=0.4)

    out_pdf = res_dir / "fig_v2_universal_cvae_aidd.pdf"
    out_png = res_dir / "fig_v2_universal_cvae_aidd.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
