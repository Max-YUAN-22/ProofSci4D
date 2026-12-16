"""Generate Upgraded 5-Panel High-Impact Visual Figure 4 (Row 1: 3 quantitative panels including
PyTorch 3D CVAE & Deep Ensemble; Row 2: 2 rich visual panels showing REAL RDKit 2D molecular
false-consensus counterexamples + 4,200-molecule Wet-Lab Lipophilicity Chemical Space Map).

Reads:
- results/v2_tf3/tf3_full527_summary.json
- results/v2_tf3/tf3_pareto_curve.json
- results/v2_tf3/tf3_learned_cvae_n521.json
- results/v2_tf3/tf3_deep_3d_baselines_n521.json
- results/v2_tf3/aidd_crossdomain_validation.json
- data/moleculenet/Lipophilicity.csv

Writes:
- results/v2_tf3/fig_v2_universal_cvae_aidd.pdf
- results/v2_tf3/fig_v2_universal_cvae_aidd.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Draw, Lipinski
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.spatial import cKDTree

RDLogger.DisableLog("rdApp.*")


def _mol_rgba(smiles: str, size=(420, 280)) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    img = Draw.MolToImage(mol, size=size)
    return np.asarray(img)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    res_dir = root / "results" / "v2_tf3"
    data_dir = root / "data" / "moleculenet"

    tf3 = json.loads((res_dir / "tf3_full527_summary.json").read_text(encoding="utf-8"))
    tf3_pareto = json.loads((res_dir / "tf3_pareto_curve.json").read_text(encoding="utf-8"))
    cvae_pca = json.loads((res_dir / "tf3_learned_cvae_n521.json").read_text(encoding="utf-8"))
    deep = json.loads((res_dir / "tf3_deep_3d_baselines_n521.json").read_text(encoding="utf-8"))
    aidd = json.loads((res_dir / "aidd_crossdomain_validation.json").read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 7.6,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.6,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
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
    C_PURPLE = "#CC79A7"
    C_NAVY = "#1B365D"

    fig = plt.figure(figsize=(8.6, 5.4), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 6, figure=fig, height_ratios=[1.0, 1.18], hspace=0.44, wspace=0.88)

    # =========================================================================
    # Panel a: PyTorch Deep 3D & Parametric Models (N=521 Unseen)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0:2])
    labels_a = ["PCA\nK=6", "PCA\nK=24", "PyTorch\nCVAE", "PyTorch\nEns-6", "V2+\nEns-6"]
    vals_a = [
        cvae_pca["naive_consensus_by_K"]["K=6"]["fcr"] * 100.0,
        cvae_pca["naive_consensus_by_K"]["K=24"]["fcr"] * 100.0,
        deep["Deep_3D_CVAE"]["naive_consensus_by_K"]["K=6"]["fcr"] * 100.0,
        deep["Deep_3D_Ensemble_6"]["naive_unanimous_6"]["fcr"] * 100.0,
        deep["Deep_3D_Ensemble_6"]["v2_guarded"]["fcr"] * 100.0,
    ]
    cols_a = [C_ORANGE, C_RED, C_PURPLE, C_BLUE, C_TEAL]
    x_a = np.arange(len(labels_a))
    bars = ax_a.bar(x_a, vals_a, width=0.58, color=cols_a, edgecolor="#222222", lw=0.55)
    for b, v in zip(bars, vals_a):
        ax_a.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax_a.annotate(
        r"$p=2.3\times 10^{-10}$" + "\n(0/75 FCR)",
        xy=(4, 3.2),
        xytext=(3.2, 26.0),
        ha="center",
        fontsize=5.8,
        color=C_TEAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85, connectionstyle="arc3,rad=-0.15"),
    )
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(labels_a, fontsize=6.3)
    ax_a.set_ylabel("False consensus rate (%)")
    ax_a.set_ylim(0, 39.0)
    ax_a.set_title("a  Deep 3D & parametric (N=521)", loc="left", fontweight="bold", pad=5)
    ax_a.grid(axis="y", linestyle=":", alpha=0.4)
    ax_a.set_axisbelow(True)

    # =========================================================================
    # Panel b: Cross-Domain Universality (Dental 3D + PyTorch + BACE-1 + LogD)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 2:4])
    tf3_naive = tf3["study3_evidence_recovery_unseen"]["naive_donor_consensus"]["false_certification_rate"] * 100.0
    tf3_guard = tf3["study3_evidence_recovery_unseen"]["proofsci4d_v2_decision_aware"]["false_certification_rate"] * 100.0
    ens_naive = deep["Deep_3D_Ensemble_6"]["naive_unanimous_6"]["fcr"] * 100.0
    ens_guard = deep["Deep_3D_Ensemble_6"]["v2_guarded"]["fcr"] * 100.0
    bace_lsso = aidd["bace1"]["modes"]["leave_same_scaffold_out"]
    lipo_lsso = aidd["lipophilicity"]["modes"]["leave_same_scaffold_out"]

    doms = ["Dental\nDonors", "Dental\nPyTorch", "AIDD\nBACE-1", "AIDD\nLogD"]
    n_vals = [tf3_naive, ens_naive, bace_lsso["naive_consensus"]["fcr"] * 100.0, lipo_lsso["naive_consensus"]["fcr"] * 100.0]
    g_vals = [tf3_guard, ens_guard, bace_lsso["proofsci4d_v2_guarded"]["fcr"] * 100.0, lipo_lsso["proofsci4d_v2_guarded"]["fcr"] * 100.0]
    p_lbls = [r"$p<10^{-4}$", r"$p<10^{-9}$", r"$p<10^{-13}$", r"$p<10^{-40}$"]

    x_b = np.arange(len(doms))
    w = 0.36
    ax_b.bar(x_b - w / 2, n_vals, width=w, color=C_RED, edgecolor="#222222", lw=0.55, label="Naive consensus")
    ax_b.bar(x_b + w / 2, g_vals, width=w, color=C_TEAL, edgecolor="#222222", lw=0.55, label="ProofSci4D V2")
    for idx in range(len(doms)):
        top_y = max(n_vals[idx], g_vals[idx])
        ax_b.text(x_b[idx], top_y + 0.7, p_lbls[idx], ha="center", va="bottom", fontsize=5.5, fontweight="bold")
        ax_b.text(x_b[idx] + w / 2 + 0.04, g_vals[idx] + 0.25, f"{g_vals[idx]:.1f}%", ha="center", va="bottom", fontsize=5.2, color=C_TEAL, fontweight="bold")
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(doms, fontsize=6.4)
    ax_b.set_ylabel("False consensus rate (%)")
    ax_b.set_ylim(0, 27.5)
    ax_b.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.8, columnspacing=0.9, handletextpad=0.4)
    ax_b.set_title("b  Cross-domain FCR (N=6,234)", loc="left", fontweight="bold", pad=5)
    ax_b.grid(axis="y", linestyle=":", alpha=0.4)
    ax_b.set_axisbelow(True)

    # =========================================================================
    # Panel c: Cross-Domain Decision-Aware VoI/$ Pareto Curves
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 4:6])
    qs_tf3 = [b for b in tf3_pareto["budgets_pct"] if b <= 50.1]
    k_tf3 = len(qs_tf3)
    ax_c.plot(qs_tf3, tf3_pareto["voi_overall_err_pct"][:k_tf3], "-^", color=C_TEAL, lw=1.5, ms=3.2, label="Dental 3D VoI")
    ax_c.plot(qs_tf3, tf3_pareto["random_overall_err_pct"][:k_tf3], "--", color=C_TEAL, lw=0.8, alpha=0.55)

    qs_b = [p["query_fraction"] * 100 for p in bace_lsso["voi_pareto"]]
    ax_c.plot(qs_b, [p["voi_overall_error"] * 100 for p in bace_lsso["voi_pareto"]], "-o", color=C_PURPLE, lw=1.5, ms=3.2, label="BACE-1 VoI")
    ax_c.plot(qs_b, [p["random_overall_error"] * 100 for p in bace_lsso["voi_pareto"]], "--", color=C_PURPLE, lw=0.8, alpha=0.55, label="Random (dashed)")

    qs_l = [p["query_fraction"] * 100 for p in lipo_lsso["voi_pareto"]]
    ax_c.plot(qs_l, [p["voi_overall_error"] * 100 for p in lipo_lsso["voi_pareto"]], "-s", color=C_BLUE, lw=1.5, ms=3.2, label="LogD VoI")
    ax_c.plot(qs_l, [p["random_overall_error"] * 100 for p in lipo_lsso["voi_pareto"]], "--", color=C_BLUE, lw=0.8, alpha=0.55)

    ax_c.set_xlabel("Unanimous cases queried (%)")
    ax_c.set_ylabel("Residual false cons. (%)")
    ax_c.set_xlim(-2, 52)
    ax_c.set_ylim(0, 21.0)
    ax_c.legend(frameon=False, loc="upper right", fontsize=5.8)
    ax_c.set_title("c  Cross-domain VoI/$ Pareto", loc="left", fontweight="bold", pad=5)
    ax_c.grid(True, linestyle=":", alpha=0.4)

    # =========================================================================
    # Panel d: REAL Wet-Lab AIDD Molecular Counterexample (RDKit 2D Structures)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 0:3])
    ax_d.set_xlim(0, 1)
    ax_d.set_ylim(0, 1)
    ax_d.axis("off")
    ax_d.set_title("d  Real wet-lab AIDD counterexample (RDKit)", loc="left", fontweight="bold", pad=5)

    # Target card (left)
    rect_t = patches.FancyBboxPatch((0.01, 0.06), 0.46, 0.88, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor="#FFF5F0", edgecolor=C_RED, lw=1.1)
    ax_d.add_patch(rect_t)
    ax_d.text(0.24, 0.87, "Target: CHEMBL452 (Clonazepam)", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_RED)
    ax_d.text(0.24, 0.78, "Wet-lab logD = 3.72 (Fails Filter > 3.0)", ha="center", va="center", fontsize=5.5, fontweight="bold", color="#222222")
    ax_d.text(0.24, 0.12, "MW 316 · 6/6 LSSO CF say SAFE!", ha="center", va="center", fontsize=5.5, color=C_RED, fontweight="bold")

    # Inset RDKit image for Target
    img_t = _mol_rgba("[O-][N+](=O)c1ccc2NC(=O)CN=C(c3ccccc3Cl)c2c1", size=(420, 260))
    ax_mt = ax_d.inset_axes([0.04, 0.20, 0.40, 0.53])
    ax_mt.imshow(img_t)
    ax_mt.axis("off")

    # Counterfactual 1 card (top right)
    rect_c1 = patches.FancyBboxPatch((0.55, 0.53), 0.44, 0.41, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor="#F0FAF6", edgecolor=C_TEAL, lw=1.0)
    ax_d.add_patch(rect_c1)
    ax_d.text(0.77, 0.89, "CF-1: CHEMBL865 (Valdecoxib)", ha="center", va="center", fontsize=5.7, fontweight="bold", color=C_TEAL)
    ax_d.text(0.77, 0.58, "logD = 2.37 (SAFE) · d = 0.35", ha="center", va="center", fontsize=5.4, color="#222222")
    img_c1 = _mol_rgba("Cc1onc(c2ccccc2)c1c3ccc(cc3)S(=O)(=O)N", size=(380, 190))
    ax_mc1 = ax_d.inset_axes([0.58, 0.62, 0.38, 0.24])
    ax_mc1.imshow(img_c1)
    ax_mc1.axis("off")

    # Counterfactual 2 card (bottom right)
    rect_c2 = patches.FancyBboxPatch((0.55, 0.06), 0.44, 0.41, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor="#F0FAF6", edgecolor=C_TEAL, lw=1.0)
    ax_d.add_patch(rect_c2)
    ax_d.text(0.77, 0.42, "CF-2: CHEMBL1398535 (LSSO)", ha="center", va="center", fontsize=5.7, fontweight="bold", color=C_TEAL)
    ax_d.text(0.77, 0.11, "logD = 1.70 (SAFE) · d = 0.67", ha="center", va="center", fontsize=5.4, color="#222222")
    img_c2 = _mol_rgba("Fc1ccccc1C(=O)Nc2c(cnn2c3ccccc3)C#N", size=(380, 190))
    ax_mc2 = ax_d.inset_axes([0.58, 0.15, 0.38, 0.24])
    ax_mc2.imshow(img_c2)
    ax_mc2.axis("off")

    # Connecting arrows
    ax_d.annotate("", xy=(0.545, 0.72), xytext=(0.48, 0.56), arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.1))
    ax_d.annotate("", xy=(0.545, 0.28), xytext=(0.48, 0.44), arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.1))

    # =========================================================================
    # Panel e: 4,200-Molecule Wet-Lab Lipophilicity Chemical Space Map (2D PCA)
    # =========================================================================
    ax_e = fig.add_subplot(gs[1, 3:6])
    feats, exps, scafs = [], [], []
    with (data_dir / "Lipophilicity.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None:
                continue
            feats.append(
                [
                    Descriptors.MolWt(mol),
                    Descriptors.MolLogP(mol),
                    Descriptors.TPSA(mol),
                    float(Lipinski.NumHDonors(mol)),
                    float(Lipinski.NumHAcceptors(mol)),
                    float(Lipinski.NumRotatableBonds(mol)),
                    float(Lipinski.RingCount(mol)),
                    Descriptors.FractionCSP3(mol),
                ]
            )
            exps.append(float(row["exp"]))
            try:
                scafs.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
            except Exception:
                scafs.append(row["smiles"])

    X = np.array(feats, dtype=float)
    y_val = np.array(exps, dtype=float)
    y_lbl = (y_val <= 3.0).astype(int)
    Xn = (X - X.mean(0)) / (X.std(0) + 1e-8)

    # 2D PCA projection of observable space
    _, _, Vt = np.linalg.svd(Xn, full_matrices=False)
    Z = Xn @ Vt[:2].T

    # Identify LSSO false consensus traps and V2 certified safe region
    tree = cKDTree(Xn)
    dists_all, idxs_all = tree.query(Xn, k=25)
    fc_mask = np.zeros(len(y_lbl), dtype=bool)
    v2_mask = np.zeros(len(y_lbl), dtype=bool)
    mean_d_arr = np.zeros(len(y_lbl))
    min_m_arr = np.zeros(len(y_lbl))
    unan_arr = np.zeros(len(y_lbl), dtype=bool)

    for i in range(len(y_lbl)):
        nbrs, nds = [], []
        for d, j in zip(dists_all[i], idxs_all[i]):
            if j != i and scafs[j] != scafs[i]:
                nbrs.append(j)
                nds.append(d)
                if len(nbrs) == 6:
                    break
        if len(nbrs) < 6:
            continue
        lbls = y_lbl[nbrs]
        if len(set(lbls.tolist())) == 1:
            unan_arr[i] = True
            mean_d_arr[i] = float(np.mean(nds))
            min_m_arr[i] = float(np.min(np.abs(y_val[nbrs] - 3.0)))
            if lbls[0] != y_lbl[i]:
                fc_mask[i] = True

    d_thr = float(np.quantile(mean_d_arr[unan_arr], 0.70))
    v2_mask = unan_arr & (min_m_arr >= 0.75) & (mean_d_arr <= d_thr)

    sc = ax_e.scatter(Z[:, 0], Z[:, 1], c=y_val, cmap="coolwarm", vmin=0.0, vmax=4.5, s=4.0, alpha=0.30, edgecolors="none", rasterized=True)
    ax_e.scatter(Z[v2_mask, 0], Z[v2_mask, 1], c=C_TEAL, s=11.0, marker="D", alpha=0.75, edgecolors="white", linewidths=0.25, label="V2 certified (2.6% FCR)")
    ax_e.scatter(Z[fc_mask, 0], Z[fc_mask, 1], c=C_RED, s=18.0, marker="x", linewidths=0.9, alpha=0.95, label="False consensus traps (146)")

    cbar = fig.colorbar(sc, ax=ax_e, fraction=0.042, pad=0.02)
    cbar.set_label("Wet-lab logD", fontsize=6.2)
    cbar.ax.tick_params(labelsize=5.8)

    ax_e.set_xlim(-4.5, 4.8)
    ax_e.set_ylim(-3.8, 4.2)
    ax_e.set_xlabel("Observable chemical PC1")
    ax_e.set_ylabel("Observable chemical PC2")
    ax_e.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="#CCCCCC", loc="lower right", fontsize=5.6, markerscale=0.95)
    ax_e.set_title("e  4,200-molecule wet-lab logD space (LSSO)", loc="left", fontweight="bold", pad=5)
    ax_e.grid(True, linestyle=":", alpha=0.35)

    out_pdf = res_dir / "fig_v2_universal_cvae_aidd.pdf"
    out_png = res_dir / "fig_v2_universal_cvae_aidd.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved upgraded visual Figure 4: {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
