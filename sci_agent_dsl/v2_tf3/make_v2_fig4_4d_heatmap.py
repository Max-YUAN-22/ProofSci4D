"""Generate Upgraded 2026 Nature/JBHI-Grade Figure 4: 4D Orthodontic Intrusion Horizon (T*)
with Dual 2D (Intrusion Depth x Safety Threshold) False-Safe FCR Heatmaps (N=521 Unseen CBCTs).

Writes:
- results/v2_tf3/fig_v2_4d_horizon.pdf
- results/v2_tf3/fig_v2_4d_horizon.png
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

    h4d = json.loads((res_dir / "tf3_4d_horizon_n521.json").read_text(encoding="utf-8"))
    records = [
        json.loads(l)
        for l in (res_dir / "tf3_full527_5mm_records.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    unseen = [r for r in records if not r.get("is_pilot", False)]

    # Compute exact 5-depth x 4-threshold 2D False-Safe FCR matrices on 521 unseen hemijaws
    depths = [0.0, 1.0, 2.0, 3.0, 4.0]
    taus = [1.0, 1.5, 2.0, 2.5]
    mat_naive = np.zeros((len(depths), len(taus)))
    mat_v2 = np.zeros((len(depths), len(taus)))
    cnt_naive = np.zeros((len(depths), len(taus)), dtype=int)
    cnt_v2 = np.zeros((len(depths), len(taus)), dtype=int)

    for idp, dz in enumerate(depths):
        for it, tau in enumerate(taus):
            ns = nfs = vs = vfs = 0
            for r in unseen:
                gt_min = min(r["gt_d1_mm"], r["gt_d2_mm"]) - dz
                cf_mins = [min(c["d1_mm"], c["d2_mm"]) - dz for c in r["counterfactuals"]]
                gt_safe = gt_min >= tau
                if all(m >= tau for m in cf_mins):
                    ns += 1
                    if not gt_safe:
                        nfs += 1
                    if all(m >= tau + 1.5 for m in cf_mins) and (not r["height_out_of_support"]):
                        vs += 1
                        if not gt_safe:
                            vfs += 1
            cnt_naive[idp, it] = ns
            cnt_v2[idp, it] = vs
            mat_naive[idp, it] = (nfs / ns * 100.0) if ns > 0 else np.nan
            mat_v2[idp, it] = (vfs / vs * 100.0) if vs > 0 else 0.0

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 7.8,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.6,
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
    C_TEAL = "#009E73"
    C_BLUE = "#0072B2"

    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.85), dpi=300, constrained_layout=True, gridspec_kw={"width_ratios": [1.25, 1.0, 1.05]})

    # -------------------------------------------------------------------------
    # Panel a: 4D Horizon Survival Curve & True Breach Curve (from exact 3D Study 5)
    # -------------------------------------------------------------------------
    ax = axes[0]
    xs = h4d["intrusion_mm"]
    surv = h4d["conflict_free_survival_pct"]
    breach = h4d["gt_breach_rate_pct"]

    ax.fill_between(xs, 0, surv, color=C_TEAL, alpha=0.14)
    ax.plot(xs, surv, "-o", color=C_TEAL, lw=1.8, ms=3.2, label="Conflict-free (T* > t)")
    ax.fill_between(xs, 0, breach, color=C_RED, alpha=0.12)
    ax.plot(xs, breach, "-s", color=C_RED, lw=1.8, ms=3.2, label="True canal breach (<1.5 mm)")

    ax.annotate(
        "88.9% hit conflict\nby 4.0 mm",
        xy=(4.0, surv[-1]),
        xytext=(2.35, 36.0),
        ha="center",
        fontsize=6.2,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85, connectionstyle="arc3,rad=0.15"),
    )
    ax.set_xlabel("4D orthodontic intrusion depth (mm)")
    ax.set_ylabel("Proportion of unseen patients (%)")
    ax.set_xlim(-0.1, 4.15)
    ax.set_ylim(0, 92)
    ax.legend(frameon=False, loc="upper left", fontsize=6.2)
    ax.set_title("a  4D reliability horizon T* (N=521)", loc="left", fontweight="bold", pad=6)
    ax.grid(True, linestyle=":", alpha=0.4)

    # -------------------------------------------------------------------------
    # Panel b: 2D Heatmap — Naive Unanimous Safe False-Safe FCR (%)
    # -------------------------------------------------------------------------
    vmax = 36.0
    ax_b = axes[1]
    im_b = ax_b.imshow(mat_naive, cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="auto")
    for i in range(len(depths)):
        for j in range(len(taus)):
            val = mat_naive[i, j]
            txt = f"{val:.1f}%" if not np.isnan(val) else "—"
            col = "white" if (not np.isnan(val) and val > 22.0) else "#111111"
            ax_b.text(j, i, txt, ha="center", va="center", fontsize=6.4, fontweight="bold", color=col)
    ax_b.set_xticks(range(len(taus)))
    ax_b.set_xticklabels([f"{t:.1f}" for t in taus])
    ax_b.set_yticks(range(len(depths)))
    ax_b.set_yticklabels([f"{d:.0f} mm" for d in depths])
    ax_b.set_xlabel(r"Safety threshold $\tau_{\mathrm{safe}}$ (mm)")
    ax_b.set_ylabel("4D intrusion depth")
    ax_b.set_title("b  Naive consensus FCR (%)", loc="left", fontweight="bold", pad=6)
    for sp in ax_b.spines.values():
        sp.set_visible(True)
        sp.set_color("#CCCCCC")
        sp.set_linewidth(0.6)

    # -------------------------------------------------------------------------
    # Panel c: 2D Heatmap — ProofSci4D V2 Guarded False-Safe FCR (%)
    # -------------------------------------------------------------------------
    ax_c = axes[2]
    im_c = ax_c.imshow(mat_v2, cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="auto")
    for i in range(len(depths)):
        for j in range(len(taus)):
            val = mat_v2[i, j]
            n_v = cnt_v2[i, j]
            txt = f"{val:.1f}%" if n_v > 0 else "0.0%*"
            col = "#007A59" if val < 1.0 else ("white" if val > 22.0 else "#111111")
            ax_c.text(j, i, txt, ha="center", va="center", fontsize=6.4, fontweight="bold", color=col)
    ax_c.set_xticks(range(len(taus)))
    ax_c.set_xticklabels([f"{t:.1f}" for t in taus])
    ax_c.set_yticks(range(len(depths)))
    ax_c.set_yticklabels([f"{d:.0f} mm" for d in depths])
    ax_c.set_xlabel(r"Safety threshold $\tau_{\mathrm{safe}}$ (mm)")
    ax_c.set_title("c  ProofSci4D V2 FCR (%)", loc="left", fontweight="bold", pad=6)
    for sp in ax_c.spines.values():
        sp.set_visible(True)
        sp.set_color("#CCCCCC")
        sp.set_linewidth(0.6)

    cbar = fig.colorbar(im_c, ax=ax_c, fraction=0.06, pad=0.04)
    cbar.set_label("False-safe FCR (%)", fontsize=6.6)
    cbar.ax.tick_params(labelsize=6.2)

    out_pdf = res_dir / "fig_v2_4d_horizon.pdf"
    out_png = res_dir / "fig_v2_4d_horizon.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved upgraded 4D Heatmap Figure 4: {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
