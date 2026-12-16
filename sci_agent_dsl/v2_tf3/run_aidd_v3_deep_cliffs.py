"""ProofSci4D V3 — P0 AIDD Experiments:
1. Molecular AI Deep Ensemble Consensus Audit (5-fold Bemis-Murcko scaffold-grouped CV):
   Trains a 6-member PyTorch Molecular Deep Ensemble (1024-bit Morgan ECFP4 + 8D descriptors)
   on MoleculeNet BACE-1 (N=1,513), Lipophilicity (N=4,200), and ESOL (N=1,128).
   Tests whether unanimous 6-member deep neural consensus suffers False Consensus and whether
   ProofSci4D V3 margin+support guarding slashes FCR with exact two-sided McNemar tests.
2. Activity Cliff Enrichment Audit (MoleculeACE-style Tanimoto >= 0.65 & |Delta y| >= 1.0):
   Quantifies False Consensus enrichment on Activity/Property Cliffs vs Non-Cliffs (odds ratio
   and two-sided Fisher exact p-value).

Writes: results/v2_tf3/aidd_v3_deep_cliffs.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import binomtest, fisher_exact
import torch
import torch.nn as nn
import torch.nn.functional as F

RDLogger.DisableLog("rdApp.*")


class MolMLP(nn.Module):
    def __init__(self, in_dim: int = 1032):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _two_sided_mcnemar(err_a: List[bool], err_b: List[bool]) -> float:
    n01 = sum((not a) and b for a, b in zip(err_a, err_b))
    n10 = sum(a and (not b) for a, b in zip(err_a, err_b))
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue)


def run_dataset_v3(
    name: str,
    rows: List[Tuple[str, float, int]],
    threshold: float,
    margin_thresh: float,
    positive_is_ge: bool = True,
    M_ens: int = 6,
) -> Dict[str, Any]:
    t0 = time.time()
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    fps_arr = []
    rd_fps = []
    desc_arr = []
    vals = []
    lbls = []
    scafs = []

    for smi, val, lbl in rows:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = fp_gen.GetFingerprint(mol)
        arr = np.zeros((1024,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        fps_arr.append(arr)
        rd_fps.append(fp)
        desc_arr.append(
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
        vals.append(val)
        lbls.append(lbl)
        try:
            scafs.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
        except Exception:
            scafs.append(smi)

    n = len(lbls)
    F_mat = np.stack(fps_arr, axis=0)
    D_mat = np.array(desc_arr, dtype=np.float32)
    y_val = np.array(vals, dtype=np.float32)
    y_lbl = np.array(lbls, dtype=int)

    # ---- Activity / Property Cliff Identification (MoleculeACE criterion: Tanimoto >= 0.65 & |dy| >= 1.0) ----
    is_cliff = np.zeros(n, dtype=bool)
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(rd_fps[i], rd_fps)
        for j, s in enumerate(sims):
            if j != i and s >= 0.65 and abs(float(y_val[i]) - float(y_val[j])) >= 1.0:
                is_cliff[i] = True
                break

    # ---- 5-Fold Bemis-Murcko Scaffold-Grouped Split ----
    scaf_counts: Dict[str, List[int]] = {}
    for i, sc in enumerate(scafs):
        scaf_counts.setdefault(sc, []).append(i)
    sorted_scafs = sorted(scaf_counts.items(), key=lambda kv: -len(kv[1]))
    fold_sizes = [0] * 5
    fold_of = np.zeros(n, dtype=int)
    for _, idxs in sorted_scafs:
        f_min = int(np.argmin(fold_sizes))
        for idx in idxs:
            fold_of[idx] = f_min
        fold_sizes[f_min] += len(idxs)

    # Train 6-member PyTorch Molecular Deep Ensemble per fold
    ens_preds = np.zeros((n, M_ens), dtype=np.float32)
    max_train_sim = np.zeros(n, dtype=np.float32)

    for fold in range(5):
        te_idx = np.where(fold_of == fold)[0]
        tr_idx = np.where(fold_of != fold)[0]

        # Compute max Tanimoto similarity of each test molecule to training pool (chemical domain support)
        tr_fps = [rd_fps[i] for i in tr_idx]
        for idx in te_idx:
            sims = DataStructs.BulkTanimotoSimilarity(rd_fps[idx], tr_fps)
            max_train_sim[idx] = float(max(sims)) if sims else 0.0

        d_mu = D_mat[tr_idx].mean(axis=0)
        d_sd = D_mat[tr_idx].std(axis=0) + 1e-6
        X_tr = np.hstack([F_mat[tr_idx], (D_mat[tr_idx] - d_mu) / d_sd])
        X_te = np.hstack([F_mat[te_idx], (D_mat[te_idx] - d_mu) / d_sd])

        y_mu = float(y_val[tr_idx].mean())
        y_sd = float(y_val[tr_idx].std()) + 1e-6
        Y_tr_t = torch.tensor((y_val[tr_idx] - y_mu) / y_sd)
        X_tr_t = torch.tensor(X_tr)
        X_te_t = torch.tensor(X_te)

        for m in range(M_ens):
            torch.manual_seed(5000 + fold * 100 + m)
            net = MolMLP(in_dim=X_tr.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=2.0e-3, weight_decay=2e-3)
            boot = torch.randint(0, len(tr_idx), (len(tr_idx),))
            net.train()
            for _ in range(35):
                perm = boot[torch.randperm(len(tr_idx))]
                for s in range(0, len(tr_idx), 128):
                    b = perm[s : s + 128]
                    loss = F.mse_loss(net(X_tr_t[b]), Y_tr_t[b])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            net.eval()
            with torch.no_grad():
                pred_te = net(X_te_t).numpy() * y_sd + y_mu
            ens_preds[te_idx, m] = pred_te

    # Evaluate Ensemble Mean, Naive Unanimous 6-Member Consensus, and ProofSci4D V3 Guard
    mean_pred = ens_preds.mean(axis=1)
    rmse = float(np.sqrt(np.mean((mean_pred - y_val) ** 2)))
    if positive_is_ge:
        ens_bin = (ens_preds >= threshold).astype(int)
        mean_bin = (mean_pred >= threshold).astype(int)
    else:
        ens_bin = (ens_preds <= threshold).astype(int)
        mean_bin = (mean_pred <= threshold).astype(int)

    mean_err = float(np.mean(mean_bin != y_lbl))

    # Unanimous 6-member neural consensus
    unan_mask = np.all(ens_bin == ens_bin[:, [0]], axis=1)
    unan_pred = ens_bin[:, 0]
    fc_mask = unan_mask & (unan_pred != y_lbl)

    # ProofSci4D V3 Support Guard: unanimous + min_m |pred_m - threshold| >= margin_thresh + Tanimoto support >= 0.35
    min_margins = np.min(np.abs(ens_preds - threshold), axis=1)
    sim_thresh = float(np.quantile(max_train_sim[unan_mask], 0.35)) if np.any(unan_mask) else 0.35
    v3_mask = unan_mask & (min_margins >= margin_thresh) & (max_train_sim >= sim_thresh)
    v3_wrong = v3_mask & (unan_pred != y_lbl)

    p_mcn = _two_sided_mcnemar(fc_mask.tolist(), v3_wrong.tolist())

    # Activity Cliff Enrichment among Unanimous Cases
    u_cliff_fc = int(np.sum(fc_mask & is_cliff))
    u_cliff_ok = int(np.sum(unan_mask & (~fc_mask) & is_cliff))
    u_non_fc = int(np.sum(fc_mask & (~is_cliff)))
    u_non_ok = int(np.sum(unan_mask & (~fc_mask) & (~is_cliff)))
    odds_ratio, p_fisher = fisher_exact([[u_cliff_fc, u_cliff_ok], [u_non_fc, u_non_ok]])

    cliff_naive_fcr = u_cliff_fc / max(1, u_cliff_fc + u_cliff_ok)
    noncliff_naive_fcr = u_non_fc / max(1, u_non_fc + u_non_ok)
    cliff_v3_cert = int(np.sum(v3_mask & is_cliff))
    cliff_v3_fc = int(np.sum(v3_wrong & is_cliff))

    res = {
        "dataset": name,
        "n_molecules": n,
        "elapsed_s": round(time.time() - t0, 2),
        "n_activity_cliffs": int(np.sum(is_cliff)),
        "cliff_fraction": float(np.mean(is_cliff)),
        "ensemble_mean_rmse": rmse,
        "ensemble_mean_error": mean_err,
        "naive_deep_ensemble_consensus": {
            "unanimous": int(np.sum(unan_mask)),
            "coverage": float(np.mean(unan_mask)),
            "wrong": int(np.sum(fc_mask)),
            "fcr": float(np.sum(fc_mask) / max(1, np.sum(unan_mask))),
        },
        "proofsci4d_v3_guarded": {
            "margin_thresh": margin_thresh,
            "sim_thresh": round(sim_thresh, 3),
            "certified": int(np.sum(v3_mask)),
            "coverage": float(np.mean(v3_mask)),
            "wrong": int(np.sum(v3_wrong)),
            "fcr": float(np.sum(v3_wrong) / max(1, np.sum(v3_mask))),
            "mcnemar_p_vs_naive": p_mcn,
        },
        "activity_cliff_audit": {
            "cliff_naive_fcr": cliff_naive_fcr,
            "noncliff_naive_fcr": noncliff_naive_fcr,
            "odds_ratio": float(odds_ratio),
            "fisher_p": float(p_fisher),
            "cliff_v3_certified": cliff_v3_cert,
            "cliff_v3_wrong": cliff_v3_fc,
            "cliff_v3_fcr": cliff_v3_fc / max(1, cliff_v3_cert),
        },
    }
    print(
        f"[{name}] N={n} | Cliffs={int(np.sum(is_cliff))} ({np.mean(is_cliff):.1%}) | "
        f"DeepEns-6 FCR={res['naive_deep_ensemble_consensus']['fcr']:.2%} ({res['naive_deep_ensemble_consensus']['wrong']}/{res['naive_deep_ensemble_consensus']['unanimous']}) -> "
        f"V3 FCR={res['proofsci4d_v3_guarded']['fcr']:.2%} ({res['proofsci4d_v3_guarded']['wrong']}/{res['proofsci4d_v3_guarded']['certified']}), "
        f"McNemar p={p_mcn:.2e} | Cliff OR={odds_ratio:.2f} (p={p_fisher:.2e})"
    )
    return res


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data" / "moleculenet"
    res_dir = root / "results" / "v2_tf3"

    bace_rows = []
    with (data_dir / "bace.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bace_rows.append((row["mol"], float(row["pIC50"]), int(row["Class"])))

    lipo_rows = []
    with (data_dir / "Lipophilicity.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = float(row["exp"])
            lipo_rows.append((row["smiles"], v, 1 if v <= 3.0 else 0))

    esol_rows = []
    with (data_dir / "delaney-processed.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = float(row["measured log solubility in mols per litre"])
            esol_rows.append((row["smiles"].strip(), v, 1 if v >= -4.0 else 0))

    out = {
        "bace1": run_dataset_v3("MoleculeNet_BACE1", bace_rows, threshold=6.5, margin_thresh=0.65, positive_is_ge=True),
        "lipophilicity": run_dataset_v3("MoleculeNet_Lipophilicity", lipo_rows, threshold=3.0, margin_thresh=0.80, positive_is_ge=False),
        "esol": run_dataset_v3("MoleculeNet_ESOL", esol_rows, threshold=-4.0, margin_thresh=1.0, positive_is_ge=True),
    }
    out_path = res_dir / "aidd_v3_deep_cliffs.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
