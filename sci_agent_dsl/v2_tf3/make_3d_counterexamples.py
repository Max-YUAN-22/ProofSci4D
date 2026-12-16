"""Render Nature-grade 3D Anatomical Counterexample Figure from Real ToothFairy3 CBCTs.

Selects the most severe strictly unseen False Consensus cases from the 527-scan study and
renders their real 3D CBCT molar crowns (5mm immutable), true hidden roots, donor counterfactual
roots, and ipsilateral mandibular nerve canal side-by-side.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sci_agent_dsl.v2_tf3.counterfactual import transplant_donor_root
from sci_agent_dsl.v2_tf3.independent_geom import truncate_crown_mm

C_CROWN = "#3B6E9C"
C_TRUE_ROOT = "#4E9A8E"
C_CF_ROOT = "#D98245"
C_CANAL = "#C85A5A"
C_DARK = "#1E293B"
C_MUTED = "#64748B"


def _subsample(pts: np.ndarray, max_pts: int = 900, seed: int = 42) -> np.ndarray:
    if len(pts) <= max_pts:
        return pts
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pts), size=max_pts, replace=False)
    return pts[idx]


def _plot_3d_panel(
    ax: Any,
    crown1: np.ndarray,
    crown2: np.ndarray,
    root1: np.ndarray,
    root2: np.ndarray,
    canal: np.ndarray,
    root_color: str,
    title: str,
    subtitle: str,
    elev: float = 10,
    azim: float = 15,
) -> None:
    c1 = _subsample(crown1, 500, 1)
    c2 = _subsample(crown2, 500, 2)
    r1 = _subsample(root1, 650, 3)
    r2 = _subsample(root2, 650, 4)
    cn = _subsample(canal, 700, 5)

    # Center all points around crown midpoint for clean mm axes
    origin = np.mean(np.vstack([c1, c2]), axis=0)
    c1, c2 = c1 - origin, c2 - origin
    r1, r2 = r1 - origin, r2 - origin
    cn = cn - origin

    ax.scatter(c1[:, 0], c1[:, 1], c1[:, 2], s=3.5, c=C_CROWN, alpha=0.85, depthshade=True, label="Visible crown (5 mm, fixed)")
    ax.scatter(c2[:, 0], c2[:, 1], c2[:, 2], s=3.5, c=C_CROWN, alpha=0.55, depthshade=True)
    ax.scatter(r1[:, 0], r1[:, 1], r1[:, 2], s=3.2, c=root_color, alpha=0.65, depthshade=True, label="Hidden roots")
    ax.scatter(r2[:, 0], r2[:, 1], r2[:, 2], s=3.2, c=root_color, alpha=0.38, depthshade=True)
    ax.scatter(cn[:, 0], cn[:, 1], cn[:, 2], s=5.0, c=C_CANAL, alpha=0.90, depthshade=True, label="Mandibular canal")

    # Label M1 and M2 above their crowns
    m1_top = np.mean(c1, axis=0)
    m2_top = np.mean(c2, axis=0)
    ax.text(m1_top[0], m1_top[1], m1_top[2] + 3.2, "M1", fontsize=8.5, fontweight="bold", color=C_DARK, ha="center")
    ax.text(m2_top[0], m2_top[1], m2_top[2] + 3.2, "M2", fontsize=8.5, fontweight="bold", color=C_DARK, ha="center")

    all_pts = np.vstack([c1, c2, r1, r2, cn])
    lo, hi = np.percentile(all_pts, 2, axis=0), np.percentile(all_pts, 98, axis=0)
    span = float(np.max(hi - lo)) * 0.60
    mid = 0.5 * (lo + hi)
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(mid[2] - span, mid[2] + span)
    ax.view_init(elev=elev, azim=azim)

    ax.set_xlabel("X (mm)", fontsize=7.2, labelpad=1)
    ax.set_ylabel("Y (mm)", fontsize=7.2, labelpad=1)
    ax.set_zlabel("Z (mm)", fontsize=7.2, labelpad=1)
    ax.tick_params(labelsize=6.5, pad=0)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.set_title(f"{title}\n{subtitle}", fontsize=8.8, fontweight="bold", color=C_DARK, pad=4)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    res_dir = root / "results" / "v2_tf3"
    cache_pkl = root / "data" / "toothfairy3" / "hemijaws_527_cache.pkl"

    with cache_pkl.open("rb") as f:
        all_hjs: List[Dict[str, Any]] = pickle.load(f)
    hj_map = {(h["scan_id"], h["side"]): h for h in all_hjs}

    records = [json.loads(l) for l in (res_dir / "tf3_full527_5mm_records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # Pick top 2 strictly unseen False Consensus cases with largest |gt_diff_mm|
    unseen_fc = [r for r in records if r["false_consensus"] and not r.get("is_pilot", False)]
    unseen_fc.sort(key=lambda r: -abs(r["gt_diff_mm"]))
    chosen = unseen_fc[:2]

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 300})
    fig = plt.figure(figsize=(12.8, 9.2), facecolor="white")

    panel_letters = [("A", "B"), ("C", "D")]
    for row_idx, rec in enumerate(chosen):
        hj = hj_map[(rec["scan_id"], rec["side"])]
        m1, m2, canal = hj["m1"], hj["m2"], hj["canal_mm"]
        c1 = truncate_crown_mm(m1.surface_mm, 5.0)
        c2 = truncate_crown_mm(m2.surface_mm, 5.0)
        r1_true = m1.surface_mm[m1.surface_mm[:, 2] < (m1.z_top - 5.0)]
        r2_true = m2.surface_mm[m2.surface_mm[:, 2] < (m2.z_top - 5.0)]

        # Best-matching donor counterfactual that caused False Consensus
        d0 = rec["counterfactuals"][0]
        donor_hj = hj_map[(d0["donor_scan"], d0["donor_side"])]
        cf1_full = transplant_donor_root(m1, donor_hj["m1"], 5.0)
        cf2_full = transplant_donor_root(m2, donor_hj["m2"], 5.0)
        r1_cf = cf1_full[cf1_full[:, 2] < (m1.z_top - 5.0)]
        r2_cf = cf2_full[cf2_full[:, 2] < (m2.z_top - 5.0)]

        l_left, l_right = panel_letters[row_idx]
        ax1 = fig.add_subplot(2, 2, row_idx * 2 + 1, projection="3d")
        _plot_3d_panel(
            ax1, c1, c2, r1_true, r2_true, canal, C_TRUE_ROOT,
            title=f"{l_left}  Unseen Case {rec['case_key']} — True Complete 3D CBCT",
            subtitle=f"True: {rec['gt_closer']} closer (d1={rec['gt_d1_mm']:.2f}, d2={rec['gt_d2_mm']:.2f}, Δ={rec['gt_diff_mm']:+.2f} mm)",
        )
        ax2 = fig.add_subplot(2, 2, row_idx * 2 + 2, projection="3d")
        _plot_3d_panel(
            ax2, c1, c2, r1_cf, r2_cf, canal, C_CF_ROOT,
            title=f"{l_right}  Same 5 mm Crown + Unanimous False-Consensus Donor ({d0['donor_scan']}_{d0['donor_side']})",
            subtitle=f"All 6 donors wrongly predict {rec['consensus_pred']} closer (d1={d0['d1_mm']:.2f}, d2={d0['d2_mm']:.2f}, Δ={d0['diff_mm']:+.2f} mm)",
        )

    # Clean shared legend at bottom
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CROWN, markersize=7, label="Immutable visible crown (top 5 mm)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TRUE_ROOT, markersize=7, label="True hidden roots (ground-truth CBCT)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CF_ROOT, markersize=7, label="Observation-consistent donor roots (false consensus)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CANAL, markersize=7, label="Ipsilateral inferior alveolar nerve canal"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0, 0.07, 1, 1])

    out_pdf = res_dir / "fig_v2_3d_counterexamples.pdf"
    out_png = res_dir / "fig_v2_3d_counterexamples.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Rendered 3D counterexamples for:", [c["case_key"] for c in chosen])
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
