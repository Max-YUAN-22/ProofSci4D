"""Generate Publication-Grade Figure 1: Unified ProofSci4D V2 Architecture Overview
(Dual-Domain: 3D/4D Dental CBCT & Wet-Lab AIDD).

Writes:
- results/v2_tf3/fig_v2_overview_architecture.pdf
- results/v2_tf3/fig_v2_overview_architecture.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


def _box(ax, x, y, w, h, fc, ec, lw=1.1, r=0.022, z=2):
    p = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.008,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(p)
    return p


def _arr(ax, x1, y1, x2, y2, col="#1B365D", lw=1.5, ls="-"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, linestyle=ls, mutation_scale=11),
        zorder=4,
    )


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    res_dir = root / "results" / "v2_tf3"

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
    C_PURPLE = "#7A5195"

    fig = plt.figure(figsize=(8.6, 3.15), dpi=300, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Stage 1: Immutable Partial Observation Y
    _box(ax, 0.015, 0.10, 0.175, 0.80, "#F2F6FA", C_BLUE, lw=1.2)
    ax.text(0.1025, 0.845, "1. Immutable Obs. Y", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_NAVY)
    ax.text(0.1025, 0.775, "Y = H(X) + noise\n(Zero Obs. Tampering)", ha="center", va="center", fontsize=6.4, color="#333333")

    _box(ax, 0.030, 0.45, 0.145, 0.24, "#FFFFFF", C_BLUE, lw=0.9, r=0.015)
    ax.text(0.1025, 0.625, "3D Dental CBCT", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C_BLUE)
    ax.text(0.1025, 0.535, "Visible 4-6 mm Crown\n(Hidden Roots & Canal)\n527 Scans / 521 Unseen", ha="center", va="center", fontsize=5.8, color="#333333")

    _box(ax, 0.030, 0.15, 0.145, 0.24, "#FFFFFF", C_PURPLE, lw=0.9, r=0.015)
    ax.text(0.1025, 0.325, "Wet-Lab AIDD", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C_PURPLE)
    ax.text(0.1025, 0.235, "8-D Coarse 2D Descr.\n(Hidden 3D/Scaffold)\n5,713 Molecules (LSSO)", ha="center", va="center", fontsize=5.8, color="#333333")

    _arr(ax, 0.194, 0.50, 0.228, 0.50, C_NAVY)

    # Stage 2: Observation-Consistent Counterfactual World Generators
    _box(ax, 0.232, 0.10, 0.215, 0.80, "#FFF8F2", C_ORANGE, lw=1.2)
    ax.text(0.3395, 0.845, "2. Counterfactual Worlds", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#9A5B00")
    ax.text(0.3395, 0.775, "W_K(Y) = { X~(1), ..., X~(K) }\nZero Same-Patient / Scaffold Leak", ha="center", va="center", fontsize=6.1, color="#333333")

    _box(ax, 0.247, 0.53, 0.185, 0.17, "#FFFFFF", C_ORANGE, lw=0.85, r=0.014)
    ax.text(0.3395, 0.650, "Non-Parametric Real-Anatomy", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#222222")
    ax.text(0.3395, 0.580, "K=6 LOPO Donors (M=10..309)\nPreserves Multimodal Tails", ha="center", va="center", fontsize=5.6, color="#444444")

    _box(ax, 0.247, 0.33, 0.185, 0.17, "#FFFFFF", C_BLUE, lw=0.85, r=0.014)
    ax.text(0.3395, 0.450, "PyTorch 3D Deep Models", ha="center", va="center", fontsize=6.3, fontweight="bold", color=C_BLUE)
    ax.text(0.3395, 0.380, "5-Fold 3D Point-VAE (24-D)\n& 6-Member Deep Ensemble", ha="center", va="center", fontsize=5.6, color="#444444")

    _box(ax, 0.247, 0.13, 0.185, 0.17, "#FFFFFF", C_RED, lw=0.85, r=0.014)
    ax.text(0.3395, 0.250, "4D Rigid-Body Rollout", ha="center", va="center", fontsize=6.3, fontweight="bold", color=C_RED)
    ax.text(0.3395, 0.180, "16-Stage Intrusion (0->4 mm)\nDecision Horizon T*(Y)", ha="center", va="center", fontsize=5.6, color="#444444")

    _arr(ax, 0.451, 0.50, 0.485, 0.50, C_NAVY)

    # Stage 3: Dual-Engine Independent Verifier & Support Guard
    _box(ax, 0.489, 0.10, 0.235, 0.80, "#EEF9F5", C_TEAL, lw=1.2)
    ax.text(0.6065, 0.845, "3. Independent Audit & Guard", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_TEAL)
    ax.text(0.6065, 0.775, "cKDTree + Brute-Force Cross-Check\n(132/132 Exact Agreement <1e-4 mm)", ha="center", va="center", fontsize=5.9, color="#333333")

    _box(ax, 0.505, 0.53, 0.203, 0.18, "#FFFFFF", C_TEAL, lw=0.9, r=0.014)
    ax.text(0.6065, 0.660, "Unanimous Consensus Check", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_NAVY)
    ax.text(0.6065, 0.585, "All K worlds agree on S(X~(k))?\nDisagreement -> Abstain Immediately", ha="center", va="center", fontsize=5.6, color="#444444")

    _box(ax, 0.505, 0.28, 0.203, 0.21, "#FFFFFF", C_RED, lw=0.9, r=0.014)
    ax.text(0.6065, 0.435, "Missing-World & Margin Guard", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_RED)
    ax.text(0.6065, 0.350, "1) Min Margin m(Y) >= tau_m\n2) Crown-Consensus Conflict c(Y)=0\n3) Support Check phi in [min, max]", ha="center", va="center", fontsize=5.5, color="#333333")

    _box(ax, 0.505, 0.13, 0.203, 0.11, C_NAVY, C_NAVY, lw=0.6, r=0.012)
    ax.text(0.6065, 0.185, "Catches Hidden False Consensus!", ha="center", va="center", fontsize=6.0, fontweight="bold", color="white")

    _arr(ax, 0.728, 0.63, 0.764, 0.68, C_TEAL)
    _arr(ax, 0.728, 0.36, 0.764, 0.32, C_RED)

    # Stage 4: Certified Decision vs Decision-Aware VoI/$ Active Acquisition
    _box(ax, 0.768, 0.53, 0.217, 0.37, "#E8F8F2", C_TEAL, lw=1.2)
    ax.text(0.8765, 0.840, "4a. Certified Decision", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax.text(0.8765, 0.725, "Pass All Guards + Witness", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#222222")
    ax.text(0.8765, 0.610, "• PyTorch Ens-6: 0.0% FCR\n• 4D Intrusion: 0.0% FCR\n• Wet-Lab LogD: 2.6% FCR", ha="center", va="center", fontsize=5.9, color="#222222")

    _box(ax, 0.768, 0.10, 0.217, 0.38, "#FFF2EC", C_RED, lw=1.2)
    ax.text(0.8765, 0.420, "4b. Decision-Aware VoI/$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_RED)
    ax.text(0.8765, 0.315, "Abstain & Acquire Evidence", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#222222")
    ax.text(0.8765, 0.195, "• Dental: Targeted CBCT /\n  Tooth-Height Check (-44% err)\n• AIDD: Wet-Lab Assay Query", ha="center", va="center", fontsize=5.8, color="#333333")

    # Feedback loop arrow from 4b back to Stage 1 (curves cleanly BELOW the boxes)
    ax.annotate(
        "",
        xy=(0.1025, 0.085),
        xytext=(0.8765, 0.085),
        arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.2, linestyle="--", connectionstyle="arc3,rad=-0.06"),
        zorder=3,
    )
    ax.text(
        0.49,
        0.032,
        "Active Evidence Feedback Loop: Update Y with Minimal-Cost Discriminative Measurement",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=C_RED,
        bbox=dict(facecolor="white", edgecolor="none", pad=2.2),
        zorder=5,
    )

    out_pdf = res_dir / "fig_v2_overview_architecture.pdf"
    out_png = res_dir / "fig_v2_overview_architecture.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
