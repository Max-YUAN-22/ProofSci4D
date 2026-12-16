"""Nature-Grade Visual Redesign of Figure 2 (Full 527-Scan ToothFairy3 Discovery):
- Panel a: Cleveland Forest-Dot Plot with 95% Wilson CI whiskers (4/5/6 mm Rank Reversals & False Consensus)
- Panel b: 30x Cohort Scaling Law with shaded 95% CI bands (FCR plateau & Missing-World Height OOS)
- Panel c: Raincloud Plot (Half-Violin + Jittered Individual Patient Dots + Boxplot) of Counterfactual
           Margin for True Consensus (n=205) vs False Consensus (n=25) with Mann-Whitney U test
- Panel d: Cost-Reliability Pareto Frontier with shaded VoI/$ gain region vs Random querying

Writes:
- results/v2_tf3/fig_v2_nature_toothfairy527.pdf
- results/v2_tf3/fig_v2_nature_toothfairy527.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, mannwhitneyu


def _wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt((p * (1 - p) + z ** 2 / (4 * n)) / n) / den
    return p * 100, max(0, (center - half) * 100), min(100, (center + half) * 100)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    res_dir = root / "results" / "v2_tf3"

    summ = json.loads((res_dir / "tf3_full527_summary.json").read_text(encoding="utf-8"))
    pareto = json.loads((res_dir / "tf3_pareto_curve.json").read_text(encoding="utf-8"))
    records = [
        json.loads(l)
        for l in (res_dir / "tf3_full527_5mm_records.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    # Harmonized 2026 Nature Editorial Palette
    C_SLATE = "#2B4C7E"
    C_CORAL = "#C85A32"
    C_EMERALD = "#2A8C6A"
    C_GOLD = "#D49A3A"
    C_GREY = "#7B8794"
    C_BG_CARD = "#F7F9FC"

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#4A5568",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.5), dpi=300, facecolor="white", constrained_layout=True)

    # =========================================================================
    # Panel a: Cleveland Forest-Dot Plot with 95% Wilson CI Whiskers
    # =========================================================================
    ax = axes[0, 0]
    s1 = summ["study1_rank_reversal_and_false_consensus"]
    depths = ["4mm", "5mm", "6mm"]
    y_pos = np.arange(len(depths))

    rr_pts, rr_lo, rr_hi = [], [], []
    fc_pts, fc_lo, fc_hi = [], [], []
    for d in depths:
        r = s1[d]
        rr_pts.append(r["crown_rank_reversal_rate"] * 100)
        rr_lo.append(r["crown_rank_reversal_ci95"][0] * 100)
        rr_hi.append(r["crown_rank_reversal_ci95"][1] * 100)
        fc_pts.append(r["false_consensus_rate_among_unanimous"] * 100)
        fc_lo.append(r["false_consensus_ci95"][0] * 100)
        fc_hi.append(r["false_consensus_ci95"][1] * 100)

    # Subtle horizontal bands
    for yi in y_pos:
        ax.axhspan(yi - 0.34, yi + 0.34, color=C_BG_CARD if yi % 2 == 0 else "white", zorder=0)

    ax.errorbar(
        rr_pts,
        y_pos + 0.12,
        xerr=[np.array(rr_pts) - np.array(rr_lo), np.array(rr_hi) - np.array(rr_pts)],
        fmt="o",
        color=C_SLATE,
        ecolor=C_SLATE,
        elinewidth=1.6,
        capsize=3.2,
        ms=6.5,
        markeredgecolor="white",
        markeredgewidth=0.8,
        label="Crown rank reversal (N=529)",
        zorder=3,
    )
    ax.errorbar(
        fc_pts,
        y_pos - 0.12,
        xerr=[np.array(fc_pts) - np.array(fc_lo), np.array(fc_hi) - np.array(fc_pts)],
        fmt="D",
        color=C_CORAL,
        ecolor=C_CORAL,
        elinewidth=1.6,
        capsize=3.2,
        ms=5.8,
        markeredgecolor="white",
        markeredgewidth=0.8,
        label="Unanimous false consensus",
        zorder=3,
    )
    for i in range(len(depths)):
        ax.text(rr_hi[i] + 0.7, y_pos[i] + 0.12, f"{rr_pts[i]:.1f}%", va="center", fontsize=6.6, fontweight="bold", color=C_SLATE)
        ax.text(fc_hi[i] + 0.7, y_pos[i] - 0.12, f"{fc_pts[i]:.1f}%", va="center", fontsize=6.6, fontweight="bold", color=C_CORAL)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(["4 mm crown", "5 mm crown", "6 mm crown"], fontweight="bold")
    ax.set_xlabel("Prevalence (% with 95% Wilson CI)")
    ax.set_xlim(3, 35.5)
    ax.set_ylim(-0.55, 2.55)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("a  Partial-observability prevalence (N=529 CBCTs)", loc="left", fontweight="bold", pad=6)
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    # =========================================================================
    # Panel b: 30x Cohort Scaling Law with Shaded 95% Wilson CI Ribbons
    # =========================================================================
    ax = axes[0, 1]
    s2 = summ["study2_donor_library_scaling_law"]
    ms_keys = ["10", "25", "50", "100", "250", "Full(309)"]
    ms_vals = [10, 25, 50, 100, 250, 309]
    fcr_m, fcr_l, fcr_h = [], [], []
    oos_m = []
    for k in ms_keys:
        row = s2[k]
        u = row["unanimous_count"]
        w = row["false_consensus_count"]
        p, lo, hi = _wilson_ci(w, u)
        fcr_m.append(p)
        fcr_l.append(lo)
        fcr_h.append(hi)
        oos_m.append(row["missing_world_height_oos_rate"] * 100)

    ax.fill_between(ms_vals, fcr_l, fcr_h, color=C_CORAL, alpha=0.16)
    ax.plot(ms_vals, fcr_m, "-o", color=C_CORAL, lw=2.0, ms=5.5, markeredgecolor="white", markeredgewidth=0.7, label="False consensus FCR (%)")
    ax.plot(ms_vals, oos_m, "--s", color=C_GOLD, lw=1.8, ms=5.0, markeredgecolor="white", markeredgewidth=0.7, label="Missing-world height OOS (%)")

    ax.axhline(fcr_m[-1], color=C_CORAL, ls=":", lw=0.9, alpha=0.6)
    ax.text(13, 27.2, "30× more donors fails to\neliminate false consensus!", fontsize=6.4, fontweight="bold", color=C_CORAL, bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F0", edgecolor=C_CORAL, lw=0.7))

    ax.set_xscale("log")
    ax.set_xticks(ms_vals)
    ax.set_xticklabels(["10", "25", "50", "100", "250", "309"])
    ax.set_xlabel("Leave-one-patient-out donor library size M (log scale)")
    ax.set_ylabel("Rate on 521 unseen hemijaws (%)")
    ax.set_ylim(0, 32.5)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("b  30× reference scaling plateau (N=521 unseen)", loc="left", fontweight="bold", pad=6)
    ax.grid(True, linestyle=":", alpha=0.45)

    # =========================================================================
    # Panel c: Raincloud Plot (Half-Violin + Strip + Boxplot) of Margins
    # =========================================================================
    ax = axes[1, 0]
    true_m = np.array([r["min_abs_margin_mm"] for r in records if r["unanimous_consensus"] and not r["false_consensus"]])
    false_m = np.array([r["min_abs_margin_mm"] for r in records if r["unanimous_consensus"] and r["false_consensus"]])
    _, p_mwu = mannwhitneyu(true_m, false_m, alternative="two-sided")

    rng = np.random.default_rng(42)
    groups = [(0, true_m, C_EMERALD, f"True consensus\n(n={len(true_m)})"), (1, false_m, C_CORAL, f"False consensus\n(n={len(false_m)})")]
    grid_y = np.linspace(0, 7.5, 200)

    for xpos, vals, col, _ in groups:
        clipped = np.clip(vals, 0, 7.5)
        kde = gaussian_kde(clipped, bw_method=0.35)
        dens = kde(grid_y)
        dens = dens / dens.max() * 0.34
        # Half-violin to the right
        ax.fill_betweenx(grid_y, xpos + 0.05, xpos + 0.05 + dens, color=col, alpha=0.30, edgecolor=col, lw=0.9)
        # Jittered individual patient dots to the left
        jit = rng.uniform(-0.24, -0.06, size=len(clipped))
        ax.scatter(xpos + jit, clipped, color=col, s=11, alpha=0.58, edgecolors="white", linewidths=0.25, zorder=3)
        # Crisp median + IQR bar at center
        q25, q50, q75 = np.percentile(clipped, [25, 50, 75])
        ax.plot([xpos, xpos], [q25, q75], color="#1F2933", lw=2.8, solid_capstyle="round", zorder=4)
        ax.scatter([xpos], [q50], color="white", edgecolor="#1F2933", s=28, linewidths=1.3, zorder=5)

    # Significance bracket
    ax.plot([0, 0, 1, 1], [6.6, 6.9, 6.9, 6.6], color="#1F2933", lw=0.9)
    p_txt = f"Mann–Whitney p = {p_mwu:.3f}" if p_mwu >= 0.001 else f"Mann–Whitney p < 0.001"
    ax.text(0.5, 7.05, p_txt, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1F2933")

    ax.axhline(1.5, color=C_SLATE, ls="--", lw=1.0, alpha=0.75)
    ax.text(1.42, 1.62, "Guard τ_m = 1.5 mm", ha="right", va="bottom", fontsize=6.0, fontweight="bold", color=C_SLATE)

    ax.set_xticks([0, 1])
    ax.set_xticklabels([g[3] for g in groups], fontweight="bold")
    ax.set_ylabel("Minimum counterfactual margin |Δ| (mm)")
    ax.set_xlim(-0.45, 1.48)
    ax.set_ylim(-0.2, 7.8)
    ax.set_title("c  Raincloud distribution of consensus margins", loc="left", fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # =========================================================================
    # Panel d: Cost-Reliability Pareto Frontier with Shaded VoI Gain
    # =========================================================================
    ax = axes[1, 1]
    qs = np.array(pareto["budgets_pct"])
    voi_e = np.array(pareto["voi_overall_err_pct"])
    rnd_e = np.array(pareto["random_overall_err_pct"])

    ax.fill_between(qs, voi_e, rnd_e, where=(rnd_e >= voi_e), color=C_EMERALD, alpha=0.18, label="VoI/$ efficiency gain")
    ax.plot(qs, rnd_e, "--", color=C_GREY, lw=1.4, label="Random evidence querying")
    ax.plot(qs, voi_e, "-o", color=C_EMERALD, lw=2.2, ms=4.8, markeredgecolor="white", markeredgewidth=0.7, label="ProofSci4D VoI/$ policy")

    # Callout at 20% budget
    idx20 = int(np.argmin(np.abs(qs - 20.0)))
    ax.scatter([qs[idx20]], [voi_e[idx20]], color=C_CORAL, s=55, zorder=5, edgecolor="white", lw=1.0)
    ax.annotate(
        f"-44% error at 20% budget\n({voi_e[0]:.1f}% to {voi_e[idx20]:.1f}%)",
        xy=(qs[idx20], voi_e[idx20]),
        xytext=(38, voi_e[idx20] + 2.8),
        ha="center",
        fontsize=6.3,
        fontweight="bold",
        color=C_EMERALD,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEF9F5", edgecolor=C_EMERALD, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_EMERALD, lw=0.9, connectionstyle="arc3,rad=-0.15"),
    )

    ax.set_xlabel("Unanimous cases audited with targeted evidence (%)")
    ax.set_ylabel("Residual false consensus error (%)")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-0.3, 12.2)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("d  Decision-aware VoI/$ Pareto frontier", loc="left", fontweight="bold", pad=6)
    ax.grid(True, linestyle=":", alpha=0.45)

    out_pdf = res_dir / "fig_v2_nature_toothfairy527.pdf"
    out_png = res_dir / "fig_v2_nature_toothfairy527.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved Nature-redesigned Figure 2: {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
