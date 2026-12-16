"""Generate Nature-grade 4-Panel Master Figure for ProofSci4D V2 (Full 527-Scan ToothFairy3 Study)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

C_BLUE = "#3B6E9C"
C_TEAL = "#4E9A8E"
C_OCHRE = "#D98245"
C_CORAL = "#C85A5A"
C_PLUM = "#8B6B9E"
C_GRAY = "#94A3B8"
C_DARK = "#1E293B"
C_MUTED = "#64748B"
C_GRID = "#E2E8F0"


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(colors=C_DARK, labelsize=8, width=0.7, length=3)
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.55, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def _panel_title(ax: plt.Axes, letter: str, title: str, y_pad: float = 1.05, title_x: float = 0.065) -> None:
    ax.text(-0.02, y_pad, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=C_DARK, va="bottom", ha="left")
    ax.text(title_x, y_pad, title, transform=ax.transAxes, fontsize=9.3, fontweight="medium", color=C_DARK, va="bottom", ha="left")


def compute_pareto_curve(records: List[Dict[str, Any]], seed: int = 42) -> Dict[str, Any]:
    """Compute true Evidence-Budget vs False Certification Rate Pareto curve on unanimous consensus cases."""
    # Focus on the 230 unanimous-consensus cases where Naive Donor Consensus makes a confident decision
    unan = [r for r in records if r["unanimous_consensus"]]
    n_u = len(unan)
    # Decision-Aware Risk Score: prioritize crown-donor conflicts + smallest counterfactual decision margin!
    risk_scores = np.array(
        [(10.0 if r["crown_donor_disagree"] else 0.0) - r["min_abs_margin_mm"] for r in unan],
        dtype=float,
    )
    order_voi = np.argsort(-risk_scores)

    budgets_pct = [0, 10, 20, 30, 40, 50, 60, 80, 100]
    voi_fcr: List[float] = []
    voi_err: List[float] = []
    rand_fcr: List[float] = []
    rand_err: List[float] = []
    rng = np.random.default_rng(seed)

    def _eval_subset(queried_idx: set) -> tuple:
        wrong, decided = 0, 0
        for i, r in enumerate(unan):
            if i in queried_idx:
                # Extra evidence (cheap height + conflict check) abstains on missing-world / conflict
                if r["height_out_of_support"] or r["crown_donor_disagree"] or r["min_abs_margin_mm"] < 0.8:
                    continue
            decided += 1
            if r["consensus_pred"] != r["gt_closer"]:
                wrong += 1
        return wrong / max(1, decided), wrong / max(1, n_u)

    for bp in budgets_pct:
        k = int(round(n_u * bp / 100.0))
        q_voi = set(order_voi[:k].tolist())
        f_v, e_v = _eval_subset(q_voi)
        voi_fcr.append(round(f_v * 100.0, 2))
        voi_err.append(round(e_v * 100.0, 2))

        # Average random querying over 50 Monte Carlo draws
        rf_list, re_list = [], []
        for _ in range(50):
            q_r = set(rng.choice(n_u, size=k, replace=False).tolist()) if k > 0 else set()
            f_r, e_r = _eval_subset(q_r)
            rf_list.append(f_r * 100.0)
            re_list.append(e_r * 100.0)
        rand_fcr.append(round(float(np.mean(rf_list)), 2))
        rand_err.append(round(float(np.mean(re_list)), 2))

    return {
        "n_unanimous": n_u,
        "budgets_pct": budgets_pct,
        "voi_fcr_pct": voi_fcr,
        "voi_overall_err_pct": voi_err,
        "random_fcr_pct": rand_fcr,
        "random_overall_err_pct": rand_err,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    res_dir = root / "results" / "v2_tf3"
    summary = json.loads((res_dir / "tf3_full527_summary.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (res_dir / "tf3_full527_5mm_records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    pareto = compute_pareto_curve(records)
    (res_dir / "tf3_pareto_curve.json").write_text(json.dumps(pareto, indent=2), encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "figure.dpi": 300})
    fig = plt.figure(figsize=(13.6, 8.2), facecolor="white")
    gs = GridSpec(2, 12, figure=fig, height_ratios=[1.0, 1.05], hspace=0.45, wspace=0.95)

    # ------------------------------------------------------------------
    # Panel A (Top-Left, 0..6): Rank Reversal & False Consensus across 4, 5, 6 mm
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0:6])
    _style_ax(ax_a, grid_axis="y")
    s1 = summary["study1_rank_reversal_and_false_consensus"]
    depths = ["4mm", "5mm", "6mm"]
    x = np.arange(len(depths))
    w = 0.34

    rev_r = [s1[d]["crown_rank_reversal_rate"] * 100 for d in depths]
    rev_lo = [rev_r[i] - s1[d]["crown_rank_reversal_ci95"][0] * 100 for i, d in enumerate(depths)]
    rev_hi = [s1[d]["crown_rank_reversal_ci95"][1] * 100 - rev_r[i] for i, d in enumerate(depths)]

    fc_r = [s1[d]["false_consensus_rate_among_unanimous"] * 100 for d in depths]
    fc_lo = [fc_r[i] - s1[d]["false_consensus_ci95"][0] * 100 for i, d in enumerate(depths)]
    fc_hi = [s1[d]["false_consensus_ci95"][1] * 100 - fc_r[i] for i, d in enumerate(depths)]

    ax_a.bar(x - w / 2, rev_r, width=w, color=C_OCHRE, alpha=0.85, label="Crown-only rank reversal (N=529)", zorder=2)
    ax_a.errorbar(x - w / 2, rev_r, yerr=[rev_lo, rev_hi], fmt="none", ecolor=C_DARK, capsize=3.5, linewidth=1.2, zorder=3)
    ax_a.bar(x + w / 2, fc_r, width=w, color=C_CORAL, alpha=0.88, label="False consensus among unanimous (N≈228)", zorder=2)
    ax_a.errorbar(x + w / 2, fc_r, yerr=[fc_lo, fc_hi], fmt="none", ecolor=C_DARK, capsize=3.5, linewidth=1.2, zorder=3)

    for i in range(len(depths)):
        ax_a.text(x[i] - w / 2, rev_r[i] + rev_hi[i] + 0.9, f"{rev_r[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9A4E1C")
        ax_a.text(x[i] + w / 2, fc_r[i] + fc_hi[i] + 0.9, f"{fc_r[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_CORAL)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["4 mm crown", "5 mm crown", "6 mm crown"], fontsize=8.2)
    ax_a.set_ylim(0, 36)
    ax_a.set_ylabel("Failure rate (% with 95% Wilson CI)")
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.4)
    _panel_title(ax_a, "A", "Prevalence across 529 real CBCT hemijaws (309 patients)", title_x=0.055)

    # ------------------------------------------------------------------
    # Panel B (Top-Right, 6..12): Donor Library Scaling Law (M = 10 -> 309)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 6:12])
    _style_ax(ax_b, grid_axis="y")
    s2 = summary["study2_donor_library_scaling_law"]
    keys_m = list(s2.keys())
    m_vals = [s2[k]["donor_scans"] for k in keys_m]
    fcr_m = [s2[k]["fcr_among_unanimous"] * 100 for k in keys_m]
    fcr_lo = [s2[k]["fcr_ci95"][0] * 100 for k in keys_m]
    fcr_hi = [s2[k]["fcr_ci95"][1] * 100 for k in keys_m]
    oos_m = [s2[k]["missing_world_height_oos_rate"] * 100 for k in keys_m]

    ax_b.plot(m_vals, oos_m, marker="s", linestyle="--", color=C_PLUM, linewidth=1.9, markersize=5.5, label="Missing world: height out-of-support (%)")
    ax_b.plot(m_vals, fcr_m, marker="o", color=C_CORAL, linewidth=2.3, markersize=6.2, label="False consensus FCR among unanimous (%)")
    ax_b.fill_between(m_vals, fcr_lo, fcr_hi, color=C_CORAL, alpha=0.14)
    ax_b.set_xscale("log")
    ax_b.set_xticks(m_vals)
    ax_b.set_xticklabels([str(m) for m in m_vals], fontsize=8.0)
    ax_b.set_ylim(0, 32)
    ax_b.set_xlabel("Reference donor library size (distinct patient CBCTs, log scale)")
    ax_b.set_ylabel("Unseen held-out rate (%, N=521)")
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.3)
    _panel_title(ax_b, "B", "Scaling donor library 30× does not eliminate false consensus", title_x=0.055)

    # ------------------------------------------------------------------
    # Panel C (Bottom-Left, 0..6): Margin Distribution (True vs False Consensus)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0:6])
    _style_ax(ax_c, grid_axis="y")
    unan = [r for r in records if r["unanimous_consensus"]]
    true_m = [r["min_abs_margin_mm"] for r in unan if not r["false_consensus"]]
    false_m = [r["min_abs_margin_mm"] for r in unan if r["false_consensus"]]
    rng_j = np.random.default_rng(7)

    bp = ax_c.boxplot([true_m, false_m], positions=[0, 1], widths=0.38, patch_artist=True, showfliers=False,
                      medianprops=dict(color=C_DARK, linewidth=1.5), whiskerprops=dict(color=C_MUTED), capprops=dict(color=C_MUTED))
    for patch, col in zip(bp["boxes"], [C_TEAL, C_CORAL]):
        patch.set_facecolor(col)
        patch.set_alpha(0.28)
        patch.set_edgecolor(col)
    ax_c.scatter(rng_j.normal(0, 0.06, len(true_m)), true_m, s=14, color=C_TEAL, alpha=0.45, zorder=3)
    ax_c.scatter(rng_j.normal(1, 0.06, len(false_m)), false_m, s=22, color=C_CORAL, alpha=0.80, zorder=4)

    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels([f"True consensus\n(n = {len(true_m)}, med = {np.median(true_m):.2f} mm)",
                          f"False consensus\n(n = {len(false_m)}, med = {np.median(false_m):.2f} mm)"], fontsize=8.0)
    ax_c.set_ylabel("Minimum counterfactual decision margin (mm)")
    _panel_title(ax_c, "C", "False consensus concentrates at thin counterfactual margins", title_x=0.055)

    # ------------------------------------------------------------------
    # Panel D (Bottom-Right, 6..12): Evidence-Budget vs FCR Pareto Frontier
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 6:12])
    _style_ax(ax_d, grid_axis="y")
    bp_x = pareto["budgets_pct"]
    ax_d.plot(bp_x, pareto["random_fcr_pct"], marker="s", linestyle="--", color=C_GRAY, linewidth=1.9, markersize=5.5, label="Random evidence querying")
    ax_d.plot(bp_x, pareto["voi_fcr_pct"], marker="o", color=C_BLUE, linewidth=2.4, markersize=6.2, label="ProofSci4D V2 Decision-Aware VoI")
    ax_d.fill_between(bp_x, pareto["voi_fcr_pct"], pareto["random_fcr_pct"], color=C_BLUE, alpha=0.12)
    ax_d.axhline(24.76, color=C_OCHRE, linestyle=":", linewidth=1.3, label="Crown-only baseline (24.8% FCR)")

    ax_d.set_xlabel("Fraction of unanimous cases queried for cheap tooth-height cue (%)")
    ax_d.set_ylabel("False certification rate — FCR (%)")
    ax_d.set_ylim(0, 28)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.3)
    _panel_title(ax_d, "D", "Evidence-cost vs. reliability Pareto frontier (N=230 unanimous)", title_x=0.055)

    fig.savefig(res_dir / "fig_v2_nature_toothfairy527.pdf", bbox_inches="tight")
    fig.savefig(res_dir / "fig_v2_nature_toothfairy527.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Pareto curve:", json.dumps(pareto, indent=2))
    print("Saved Nature V2 Master Figure to:", res_dir / "fig_v2_nature_toothfairy527.png")


if __name__ == "__main__":
    main()
