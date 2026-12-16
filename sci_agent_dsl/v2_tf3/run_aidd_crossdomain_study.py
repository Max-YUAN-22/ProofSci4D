"""Study 7: Cross-Domain Quantitative Validation on Real Wet-Lab AIDD (MoleculeNet BACE-1 & Lipophilicity).

Tests whether the exact same Partial-Observability -> False Consensus -> Decision-Aware VoI
phenomenon observed in 3D/4D Dental CBCT (ToothFairy3) generalizes to real wet-lab drug discovery:

- Dataset A: MoleculeNet BACE-1 (N=1,513 real wet-lab BACE-1 inhibitors; binary potency Class / pIC50).
- Dataset B: MoleculeNet Lipophilicity (N=4,200 real wet-lab AstraZeneca logD measurements; ADMET safety
  threshold logD <= 3.0).

Exact formal mapping to ProofSci4D V2:
- Visible partial observation Y: 8 coarse 2D physicochemical descriptors (MW, MolLogP, TPSA, HBD, HBA,
  NumRotatableBonds, RingCount, FractionCSP3) — fast low-fidelity screening summary.
- Hidden fine structure X: Full stereochemical / circular substructure (Morgan ECFP4) & wet-lab binding/logD.
- Observation-consistent counterfactual worlds W_K(Y): K=6 nearest distinct molecules in standardized Y-space
  (strictly leave-one-molecule-out, plus leave-same-scaffold-out sensitivity).
- Naive Consensus: Certify when all K=6 counterfactual worlds unanimously agree on the binary decision.
- ProofSci4D V2 Support-Guarded + VoI: Require unanimous consensus AND continuous safety/potency margin
  >= tau_m AND observable-space support distance <= tau_d; rank residual unanimous cases by Decision-Aware VoI.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.spatial import cKDTree
from scipy.stats import binomtest

RDLogger.DisableLog("rdApp.*")


def _coarse_2d_descriptors(mol: Chem.Mol) -> np.ndarray:
    return np.array(
        [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            float(Lipinski.NumHDonors(mol)),
            float(Lipinski.NumHAcceptors(mol)),
            float(Lipinski.NumRotatableBonds(mol)),
            float(Lipinski.RingCount(mol)),
            Descriptors.FractionCSP3(mol),
        ],
        dtype=np.float64,
    )


def _two_sided_mcnemar(err_a: List[bool], err_b: List[bool]) -> Dict[str, Any]:
    n01 = sum((not a) and b for a, b in zip(err_a, err_b))
    n10 = sum(a and (not b) for a, b in zip(err_a, err_b))
    p = float(binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue) if (n01 + n10) > 0 else 1.0
    return {"n01": n01, "n10": n10, "p_two_sided": p}


def evaluate_aidd_dataset(
    name: str,
    rows: List[Tuple[str, float, int]],
    threshold: float,
    margin_thresh: float,
    support_quantile: float = 0.75,
    K: int = 6,
) -> Dict[str, Any]:
    """Run full counterfactual False Consensus + Support Guard + VoI Pareto analysis."""
    feats = []
    vals = []
    labels = []
    scaffolds = []
    for smi, val, lbl in rows:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        feats.append(_coarse_2d_descriptors(mol))
        vals.append(val)
        labels.append(lbl)
        try:
            scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
        except Exception:
            scaffolds.append(smi)

    X = np.stack(feats, axis=0)
    y_val = np.array(vals, dtype=np.float64)
    y_lbl = np.array(labels, dtype=int)
    n = len(y_lbl)

    # Standardize coarse observable Y
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-8
    Xn = (X - mu) / sd
    tree = cKDTree(Xn)

    # Query K+15 nearest neighbors to support leave-one-molecule-out (and leave-same-scaffold-out)
    dists_all, idxs_all = tree.query(Xn, k=min(K + 30, n))

    # Mode 1: Leave-one-molecule-out (LOMO)
    # Mode 2: Leave-same-scaffold-out (LSSO, stricter cross-scaffold generalization)
    results_by_mode: Dict[str, Any] = {}
    for mode in ["leave_one_molecule_out", "leave_same_scaffold_out"]:
        naive_unan = 0
        naive_wrong = 0
        naive_errs: List[bool] = []
        nn1_wrong = 0

        min_margins = np.zeros(n)
        mean_dists = np.zeros(n)
        unan_flags = np.zeros(n, dtype=bool)
        unan_preds = np.zeros(n, dtype=int)

        for i in range(n):
            nbrs = []
            nbr_dists = []
            for d_j, j in zip(dists_all[i], idxs_all[i]):
                if j == i:
                    continue
                if mode == "leave_same_scaffold_out" and scaffolds[j] == scaffolds[i]:
                    continue
                nbrs.append(j)
                nbr_dists.append(float(d_j))
                if len(nbrs) == K:
                    break
            if len(nbrs) < K:
                # Fallback if scaffold is huge
                for d_j, j in zip(dists_all[i], idxs_all[i]):
                    if j != i and j not in nbrs:
                        nbrs.append(j)
                        nbr_dists.append(float(d_j))
                        if len(nbrs) == K:
                            break

            if y_lbl[nbrs[0]] != y_lbl[i]:
                nn1_wrong += 1

            cf_lbls = y_lbl[nbrs]
            cf_vals = y_val[nbrs]
            mean_dists[i] = float(np.mean(nbr_dists))
            min_margins[i] = float(np.min(np.abs(cf_vals - threshold)))

            if len(set(cf_lbls.tolist())) == 1:
                unan_flags[i] = True
                unan_preds[i] = int(cf_lbls[0])
                naive_unan += 1
                is_err = int(cf_lbls[0]) != int(y_lbl[i])
                if is_err:
                    naive_wrong += 1
                naive_errs.append(is_err)
            else:
                naive_errs.append(False)

        # ProofSci4D V2 Support + Margin Guard
        dist_thresh = float(np.quantile(mean_dists[unan_flags], support_quantile)) if np.any(unan_flags) else 1.0
        g_cert = 0
        g_wrong = 0
        g_errs: List[bool] = []
        for i in range(n):
            if unan_flags[i] and min_margins[i] >= margin_thresh and mean_dists[i] <= dist_thresh:
                g_cert += 1
                is_err = int(unan_preds[i]) != int(y_lbl[i])
                if is_err:
                    g_wrong += 1
                g_errs.append(is_err)
            else:
                g_errs.append(False)

        mcn = _two_sided_mcnemar(naive_errs, g_errs)

        # VoI Pareto on unanimous cases: risk = -min_margin / sd + mean_dist / sd
        u_idx = np.where(unan_flags)[0]
        n_u = len(u_idx)
        u_margins = min_margins[u_idx]
        u_dists = mean_dists[u_idx]
        u_wrong = np.array([int(unan_preds[i]) != int(y_lbl[i]) for i in u_idx], dtype=bool)
        risk = -(u_margins - u_margins.mean()) / (u_margins.std() + 1e-8) + 0.5 * (u_dists - u_dists.mean()) / (
            u_dists.std() + 1e-8
        )
        voi_order = np.argsort(-risk)
        rng = np.random.default_rng(42)
        pareto = []
        for frac in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
            q = int(round(frac * n_u))
            voi_rem = int(np.sum(u_wrong[voi_order[q:]]))
            rand_rems = [int(np.sum(u_wrong[rng.permutation(n_u)[q:]])) for _ in range(100)]
            pareto.append(
                {
                    "query_fraction": frac,
                    "queries": q,
                    "voi_remaining_wrong": voi_rem,
                    "voi_overall_error": voi_rem / n_u if n_u else 0.0,
                    "random_overall_error": float(np.mean(rand_rems)) / n_u if n_u else 0.0,
                }
            )

        results_by_mode[mode] = {
            "n_molecules": n,
            "nn1_error_rate": nn1_wrong / n,
            "naive_consensus": {
                "unanimous": naive_unan,
                "coverage": naive_unan / n,
                "wrong": naive_wrong,
                "fcr": naive_wrong / naive_unan if naive_unan else 0.0,
                "overall_error": naive_wrong / n,
            },
            "proofsci4d_v2_guarded": {
                "margin_thresh": margin_thresh,
                "dist_thresh": dist_thresh,
                "certified": g_cert,
                "coverage": g_cert / n,
                "wrong": g_wrong,
                "fcr": g_wrong / g_cert if g_cert else 0.0,
                "overall_error": g_wrong / n,
                "mcnemar_vs_naive": mcn,
            },
            "voi_pareto": pareto,
        }

    return {"dataset": name, "n_valid_molecules": n, "K": K, "modes": results_by_mode}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data" / "moleculenet"
    res_dir = root / "results" / "v2_tf3"

    # 1. Load BACE-1 (Class == 1 corresponds to potent inhibitor; pIC50 threshold ~6.5)
    bace_rows: List[Tuple[str, float, int]] = []
    with (data_dir / "bace.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bace_rows.append((row["mol"], float(row["pIC50"]), int(row["Class"])))

    # 2. Load Lipophilicity (AstraZeneca wet-lab logD; safe ADMET threshold logD <= 3.0)
    lipo_rows: List[Tuple[str, float, int]] = []
    with (data_dir / "Lipophilicity.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            exp_val = float(row["exp"])
            lipo_rows.append((row["smiles"], exp_val, 1 if exp_val <= 3.0 else 0))

    res_bace = evaluate_aidd_dataset(
        name="MoleculeNet_BACE1",
        rows=bace_rows,
        threshold=6.5,
        margin_thresh=0.5,
        support_quantile=0.70,
        K=6,
    )
    res_lipo = evaluate_aidd_dataset(
        name="MoleculeNet_Lipophilicity",
        rows=lipo_rows,
        threshold=3.0,
        margin_thresh=0.75,
        support_quantile=0.70,
        K=6,
    )

    # 3. Load ESOL (Delaney wet-lab aqueous solubility; oral drug solubility threshold logS >= -4.0)
    esol_rows: List[Tuple[str, float, int]] = []
    with (data_dir / "delaney-processed.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            val = float(row["measured log solubility in mols per litre"])
            esol_rows.append((row["smiles"].strip(), val, 1 if val >= -4.0 else 0))

    res_esol = evaluate_aidd_dataset(
        name="MoleculeNet_ESOL",
        rows=esol_rows,
        threshold=-4.0,
        margin_thresh=1.0,
        support_quantile=0.70,
        K=6,
    )

    out = {"bace1": res_bace, "lipophilicity": res_lipo, "esol": res_esol}
    out_path = res_dir / "aidd_crossdomain_validation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Study 7 (Cross-Domain AIDD Validation) complete!")
    for k, v in out.items():
        m = v["modes"]["leave_same_scaffold_out"]
        nc = m["naive_consensus"]
        gd = m["proofsci4d_v2_guarded"]
        print(
            f"[{k} | LSSO] N={m['n_molecules']} | 1NN-Err={m['nn1_error_rate']:.1%} | "
            f"Naive-Cons FCR={nc['fcr']:.2%} ({nc['wrong']}/{nc['unanimous']}) -> "
            f"V2-Guarded FCR={gd['fcr']:.2%} ({gd['wrong']}/{gd['certified']}), "
            f"McNemar p={gd['mcnemar_vs_naive']['p_two_sided']:.2e}"
        )


if __name__ == "__main__":
    main()
