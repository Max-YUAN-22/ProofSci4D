"""Generate Elsevier Medical Image Analysis (MedIA) Graphical Abstract (300 DPI, 11.0 x 4.4 in).

Writes:
- paper/media_submission/graphical_abstract_media.pdf
- paper/media_submission/graphical_abstract_media.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def _draw_box(ax, x, y, w, h, fc, ec, lw=1.2, radius=0.025, zorder=2):
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "paper" / "media_submission"
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    C_NAVY = "#1B365D"
    C_BLUE = "#0072B2"
    C_TEAL = "#009E73"
    C_RED = "#D55E00"
    C_ORANGE = "#E69F00"
    C_BG_L = "#F4F7FA"
    C_BG_M = "#FFF6F0"
    C_BG_R = "#EEF9F5"

    fig = plt.figure(figsize=(11.0, 4.4), dpi=300, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top Banner
    ax.text(
        0.5,
        0.945,
        "Beyond Consensus: Counterfactual Anatomical Worlds & Decision-Aware Evidence Recovery (N = 6,234 Real Instances)",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=C_NAVY,
    )
    ax.plot([0.03, 0.97], [0.90, 0.90], color="#D0D7DE", lw=1.0)

    # =========================================================================
    # Column 1: Partial Observability Problem (x: 0.025 .. 0.275)
    # =========================================================================
    _draw_box(ax, 0.025, 0.06, 0.245, 0.80, C_BG_L, C_BLUE, lw=1.3)
    ax.text(0.1475, 0.825, "1. Partial Observability", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_NAVY)
    ax.text(0.1475, 0.775, "527 Real ToothFairy3 CBCTs\n(529 Hemijaws · 521 Unseen)", ha="center", va="center", fontsize=7.6, color="#333333")

    # Schematic Crown vs Hidden Root + Canal
    _draw_box(ax, 0.055, 0.56, 0.185, 0.13, "#FFFFFF", C_BLUE, lw=1.0, radius=0.015)
    ax.text(0.1475, 0.655, "Immutable Visible Crown (5 mm)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_BLUE)
    ax.text(0.1475, 0.595, "Y = H(X)   [Zero Observation Tampering]", ha="center", va="center", fontsize=6.5, color="#444444")

    _draw_box(ax, 0.055, 0.35, 0.185, 0.16, "#FFF0E6", C_RED, lw=1.0, radius=0.015)
    ax.text(0.1475, 0.47, "Hidden Sub-Gingival Anatomy", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_RED)
    ax.text(0.1475, 0.405, "Unobserved M1/M2 Roots\n& Mandibular Nerve Canal B", ha="center", va="center", fontsize=6.8, color="#333333")

    # Key Stat Pill
    _draw_box(ax, 0.055, 0.10, 0.185, 0.20, C_NAVY, C_NAVY, lw=0.8, radius=0.015)
    ax.text(0.1475, 0.245, "24.8%", ha="center", va="center", fontsize=15.0, fontweight="bold", color="white")
    ax.text(0.1475, 0.165, "Crown-Only Rank Reversals\n(131/529; 132/132 Dual-Engine Verified)", ha="center", va="center", fontsize=6.4, color="#E2ECF5")

    # Arrow 1 -> 2
    ax.annotate("", xy=(0.312, 0.46), xytext=(0.278, 0.46), arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=2.0, mutation_scale=14))

    # =========================================================================
    # Column 2: Two Refuted Assumptions (x: 0.315 .. 0.645)
    # =========================================================================
    _draw_box(ax, 0.315, 0.06, 0.330, 0.80, C_BG_M, C_RED, lw=1.3)
    ax.text(0.480, 0.825, "2. Two Refuted Assumptions", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_RED)

    # Embedded Mini-Plot A: Reconstruction-Decision Inversion (rho = -1.00)
    ax_m1 = fig.add_axes([0.365, 0.495, 0.255, 0.26])
    ax_m1.set_facecolor("white")
    chamfer = [0.857, 1.315, 1.908, 2.090]
    rel = [71.79, 73.32, 74.09, 75.43]
    ax_m1.plot(chamfer, rel, "-o", color=C_RED, lw=1.8, ms=4.5)
    ax_m1.scatter([0.857], [94.15], color=C_TEAL, s=42, marker="*", zorder=5)
    ax_m1.text(0.95, 92.5, "ProofSci4D V2 (94.2%)", fontsize=6.2, fontweight="bold", color=C_TEAL)
    ax_m1.text(1.48, 77.5, "Spearman ρ = -1.00\n(Lower Chamfer -> Worse Decision!)", fontsize=5.8, color=C_RED, ha="center", fontweight="bold")
    ax_m1.set_xlabel("3D Root Chamfer Error (mm, lower=better)", fontsize=6.0, labelpad=1.5)
    ax_m1.set_ylabel("Reliability (%)", fontsize=6.0, labelpad=1.5)
    ax_m1.set_ylim(69, 99)
    ax_m1.set_xlim(0.7, 2.25)
    ax_m1.tick_params(labelsize=5.8)
    ax_m1.spines["top"].set_visible(False)
    ax_m1.spines["right"].set_visible(False)
    ax_m1.grid(True, linestyle=":", alpha=0.4)
    ax_m1.set_title("A. 3D Reconstruction–Decision Inversion", fontsize=6.8, fontweight="bold", loc="left", pad=2.5, color="#222222")

    # Embedded Mini-Plot B: Sample-Size Consensus Paradox
    ax_m2 = fig.add_axes([0.365, 0.125, 0.255, 0.25])
    ax_m2.set_facecolor("white")
    ks = ["Gen K=6", "Gen K=12", "Gen K=24", "V2 Real-CF"]
    fcrs = [20.7, 24.3, 32.6, 5.9]
    cols = [C_ORANGE, "#E06D1B", C_RED, C_TEAL]
    bars = ax_m2.bar(range(4), fcrs, color=cols, edgecolor="#222222", lw=0.5, width=0.55)
    for b, v in zip(bars, fcrs):
        ax_m2.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax_m2.set_xticks(range(4))
    ax_m2.set_xticklabels(ks, fontsize=5.8)
    ax_m2.set_ylabel("False Cons. (%)", fontsize=6.0, labelpad=1.5)
    ax_m2.set_ylim(0, 41)
    ax_m2.tick_params(labelsize=5.8)
    ax_m2.spines["top"].set_visible(False)
    ax_m2.spines["right"].set_visible(False)
    ax_m2.grid(axis="y", linestyle=":", alpha=0.4)
    ax_m2.set_title("B. Learned 3D Gen Paradox (More K -> Higher FCR)", fontsize=6.8, fontweight="bold", loc="left", pad=2.5, color="#222222")

    # Arrow 2 -> 3
    ax.annotate("", xy=(0.687, 0.46), xytext=(0.653, 0.46), arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=2.0, mutation_scale=14))

    # =========================================================================
    # Column 3: ProofSci4D V2 Solution & Cross-Domain Impact (x: 0.690 .. 0.975)
    # =========================================================================
    _draw_box(ax, 0.690, 0.06, 0.285, 0.80, C_BG_R, C_TEAL, lw=1.3)
    ax.text(0.8325, 0.825, "3. ProofSci4D V2 Solution", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_TEAL)
    ax.text(0.8325, 0.772, "Real-Anatomy Counterfactuals\n+ Support Guard + Decision-Aware VoI/$", ha="center", va="center", fontsize=7.3, color="#222222", fontweight="bold")

    # Result Card 1: 3D Dental CBCT
    _draw_box(ax, 0.712, 0.545, 0.241, 0.165, "#FFFFFF", C_TEAL, lw=1.0, radius=0.015)
    ax.text(0.8325, 0.675, "3D Dental CBCT (N = 521 Unseen)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_NAVY)
    ax.text(0.8325, 0.610, "FCR: 10.9% -> 5.9%   |   Rel: 94.2%", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax.text(0.8325, 0.568, "McNemar p = 6.1e-5  ·  -44% err @ 20% VoI", ha="center", va="center", fontsize=6.2, color="#444444")

    # Result Card 2: 4D Orthodontic Intrusion Horizon
    _draw_box(ax, 0.712, 0.335, 0.241, 0.165, "#FFFFFF", C_TEAL, lw=1.0, radius=0.015)
    ax.text(0.8325, 0.465, "4D Intrusion Horizon T* (0 -> 4 mm)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_NAVY)
    ax.text(0.8325, 0.400, "4D False-Safe FCR: 22.2% -> 0.0%", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax.text(0.8325, 0.358, "88.9% hit conflict; 0.0% breach @ 2 & 4 mm", ha="center", va="center", fontsize=6.2, color="#444444")

    # Result Card 3: Cross-Domain AIDD
    _draw_box(ax, 0.712, 0.110, 0.241, 0.180, "#FFFFFF", C_BLUE, lw=1.0, radius=0.015)
    ax.text(0.8325, 0.255, "Cross-Domain Wet-Lab AIDD (N = 5,713)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_NAVY)
    ax.text(0.8325, 0.195, "LogD FCR: 9.7% -> 2.6% (p = 1.1e-41)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_BLUE)
    ax.text(0.8325, 0.142, "BACE-1 FCR: 18.6% -> 13.3% (p = 1.4e-14)", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C_BLUE)

    out_pdf = out_dir / "graphical_abstract_media.pdf"
    out_png = out_dir / "graphical_abstract_media.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
