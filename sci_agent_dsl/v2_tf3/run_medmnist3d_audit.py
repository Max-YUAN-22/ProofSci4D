"""Study 10 (ICML-Grade Multi-Modality 3D Medical Imaging Audit):
Partial 2D-Slice Observability vs Full 3D Volumetric Diagnosis on Two Real Clinical 3D Cohorts:
1. NoduleMNIST3D (LIDC-IDRI 3D Lung CT Nodules: 1,158 train / 165 val / 310 test; N=1,633).
2. VesselMNIST3D (IntrA 3D Brain MRA Aneurysms: 1,335 train / 191 val / 382 test; N=1,909).

Formal mapping to ProofSci4D:
- Visible partial observation Y: Single central 2D axial slice (vol[14, :, :], 3.6% of voxels),
  concealing 27 hidden 3D volumetric slices.
- Full state X: Complete 28x28x28 3D clinical volume + ground-truth malignancy/aneurysm diagnosis.
- Models:
  * PyTorch 3D CNN Upper Bound (full 3D volume).
  * 6-Member PyTorch 2D CNN Deep Ensemble (partial 2D central slice only, 6 independent seeds).
  * ProofSci4D V3 Margin + Feature-Support Guard + Decision-Aware VoI/$ Pareto.

Writes: results/v2_tf3/medmnist3d_multiorgan_audit.json
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List

import medmnist
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import binomtest
import torch
import torch.nn as nn
import torch.nn.functional as F


class Partial2DCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * 4, 32), nn.GELU(), nn.Linear(32, 1))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x)).squeeze(-1)


class Full3DCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(1, 12, 3, padding=1),
            nn.BatchNorm3d(12),
            nn.GELU(),
            nn.MaxPool3d(2),
            nn.Conv3d(12, 24, 3, padding=1),
            nn.BatchNorm3d(24),
            nn.GELU(),
            nn.AdaptiveAvgPool3d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(24 * 8, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x)).squeeze(-1)


def _two_sided_mcnemar(err_a: List[bool], err_b: List[bool]) -> float:
    n01 = sum((not a) and b for a, b in zip(err_a, err_b))
    n10 = sum(a and (not b) for a, b in zip(err_a, err_b))
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue)


def run_medmnist3d_dataset(cls_name: str, data_root: Path, margin_thresh: float = 1.6, M_ens: int = 6) -> Dict[str, Any]:
    t0 = time.time()
    cls = getattr(medmnist, cls_name)
    ds_tr = cls(split="train", root=str(data_root), download=False)
    ds_va = cls(split="val", root=str(data_root), download=False)
    ds_te = cls(split="test", root=str(data_root), download=False)

    # Combine official train + val for training, keep official test strictly held out
    V_tr = np.concatenate([ds_tr.imgs, ds_va.imgs], axis=0).astype(np.float32) / 255.0
    y_tr = np.concatenate([ds_tr.labels, ds_va.labels], axis=0).reshape(-1).astype(np.float32)
    V_te = ds_te.imgs.astype(np.float32) / 255.0
    y_te = ds_te.labels.reshape(-1).astype(int)

    # Handle shape (N, 28, 28, 28) vs (N, 1, 28, 28, 28)
    if V_tr.ndim == 5:
        V_tr = V_tr[:, 0]
        V_te = V_te[:, 0]

    # Partial 2D observation: central axial slice z=14
    X2_tr = V_tr[:, 14:15, :, :]  # (N, 1, 28, 28)
    X2_te = V_te[:, 14:15, :, :]

    # Positive class weight for imbalanced clinical datasets
    pos_rate = float(np.mean(y_tr))
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-4)], dtype=torch.float32)

    # 1. Train Full 3D CNN Upper Bound
    torch.manual_seed(2026)
    net3d = Full3DCNN()
    opt3 = torch.optim.AdamW(net3d.parameters(), lr=2e-3, weight_decay=1e-3)
    X3_tr_t = torch.tensor(V_tr[:, None, :, :, :])
    y_tr_t = torch.tensor(y_tr)
    net3d.train()
    for _ in range(18):
        perm = torch.randperm(len(y_tr))
        for s in range(0, len(y_tr), 64):
            b = perm[s : s + 64]
            loss = F.binary_cross_entropy_with_logits(net3d(X3_tr_t[b]), y_tr_t[b], pos_weight=pos_weight)
            opt3.zero_grad()
            loss.backward()
            opt3.step()
    net3d.eval()
    with torch.no_grad():
        logits3 = net3d(torch.tensor(V_te[:, None, :, :, :])).numpy()
    err_3d = float(np.mean((logits3 >= 0.0).astype(int) != y_te))

    # 2. Train 6-Member Partial-2D CNN Deep Ensemble
    X2_tr_t = torch.tensor(X2_tr)
    X2_te_t = torch.tensor(X2_te)
    ens_logits = np.zeros((len(y_te), M_ens), dtype=np.float32)
    tr_feats_list = []
    te_feats_list = []

    for m in range(M_ens):
        torch.manual_seed(6000 + m * 17)
        net = Partial2DCNN()
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-3)
        boot = torch.randint(0, len(y_tr), (len(y_tr),))
        net.train()
        for _ in range(28):
            perm = boot[torch.randperm(len(y_tr))]
            for s in range(0, len(y_tr), 64):
                b = perm[s : s + 64]
                loss = F.binary_cross_entropy_with_logits(net(X2_tr_t[b]), y_tr_t[b], pos_weight=pos_weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            ens_logits[:, m] = net(X2_te_t).numpy()
            if m == 0:
                tr_feats_list.append(net.features(X2_tr_t).numpy())
                te_feats_list.append(net.features(X2_te_t).numpy())

    # Latent feature kNN support distance (missing-world OOD guard)
    tr_f = tr_feats_list[0]
    te_f = te_feats_list[0]
    f_mu = tr_f.mean(0)
    f_sd = tr_f.std(0) + 1e-6
    tree_f = cKDTree((tr_f - f_mu) / f_sd)
    ood_dists = np.mean(tree_f.query((te_f - f_mu) / f_sd, k=5)[0], axis=1)

    ens_bin = (ens_logits >= 0.0).astype(int)
    mean_bin = (ens_logits.mean(axis=1) >= 0.0).astype(int)
    err_2d_mean = float(np.mean(mean_bin != y_te))

    unan_mask = np.all(ens_bin == ens_bin[:, [0]], axis=1)
    unan_pred = ens_bin[:, 0]
    fc_mask = unan_mask & (unan_pred != y_te)

    # ProofSci4D V3 Guard: unanimous + min_m |logit_m| >= margin_thresh + feature OOD <= 70th pct
    min_margins = np.min(np.abs(ens_logits), axis=1)
    ood_thr = float(np.quantile(ood_dists[unan_mask], 0.70)) if np.any(unan_mask) else 10.0
    v3_mask = unan_mask & (min_margins >= margin_thresh) & (ood_dists <= ood_thr)
    v3_wrong = v3_mask & (unan_pred != y_te)
    p_mcn = _two_sided_mcnemar(fc_mask.tolist(), v3_wrong.tolist())

    # VoI Pareto on unanimous cases (prioritize smallest margin + largest OOD distance)
    u_idx = np.where(unan_mask)[0]
    n_u = len(u_idx)
    u_wrong = fc_mask[u_idx]
    risk = -(min_margins[u_idx] - min_margins[u_idx].mean()) / (min_margins[u_idx].std() + 1e-6) + 0.5 * (
        ood_dists[u_idx] - ood_dists[u_idx].mean()
    ) / (ood_dists[u_idx].std() + 1e-6)
    voi_order = np.argsort(-risk)
    rng = np.random.default_rng(42)
    pareto = []
    for frac in [0.0, 0.2, 0.4]:
        q = int(round(frac * n_u))
        v_rem = int(np.sum(u_wrong[voi_order[q:]]))
        r_rem = float(np.mean([int(np.sum(u_wrong[rng.permutation(n_u)[q:]])) for _ in range(100)]))
        pareto.append({"query_frac": frac, "voi_err": v_rem / n_u, "rand_err": r_rem / n_u})

    res = {
        "dataset": cls_name,
        "n_total": len(y_tr) + len(y_te),
        "n_test": len(y_te),
        "elapsed_s": round(time.time() - t0, 2),
        "full_3d_cnn_error": err_3d,
        "partial_2d_ens_mean_error": err_2d_mean,
        "naive_2d_deep_ensemble": {
            "unanimous": int(np.sum(unan_mask)),
            "coverage": float(np.mean(unan_mask)),
            "wrong": int(np.sum(fc_mask)),
            "fcr": float(np.sum(fc_mask) / max(1, np.sum(unan_mask))),
        },
        "proofsci4d_v3_guarded": {
            "certified": int(np.sum(v3_mask)),
            "coverage": float(np.mean(v3_mask)),
            "wrong": int(np.sum(v3_wrong)),
            "fcr": float(np.sum(v3_wrong) / max(1, np.sum(v3_mask))),
            "mcnemar_p_vs_naive": p_mcn,
        },
        "voi_pareto": pareto,
    }
    print(
        f"[{cls_name}] Total={res['n_total']} (Test={len(y_te)}) | 3D-CNN Err={err_3d:.1%} vs 2D-Partial Err={err_2d_mean:.1%} | "
        f"Naive 2D-Ens FCR={res['naive_2d_deep_ensemble']['fcr']:.2%} ({res['naive_2d_deep_ensemble']['wrong']}/{res['naive_2d_deep_ensemble']['unanimous']}) -> "
        f"V3 FCR={res['proofsci4d_v3_guarded']['fcr']:.2%} ({res['proofsci4d_v3_guarded']['wrong']}/{res['proofsci4d_v3_guarded']['certified']}), "
        f"McNemar p={p_mcn:.2e}"
    )
    return res


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data_root = root / "data" / "medmnist3d"
    res_dir = root / "results" / "v2_tf3"

    out = {
        "NoduleMNIST3D": run_medmnist3d_dataset("NoduleMNIST3D", data_root, margin_thresh=1.6),
        "VesselMNIST3D": run_medmnist3d_dataset("VesselMNIST3D", data_root, margin_thresh=1.8),
    }
    out_path = res_dir / "medmnist3d_multiorgan_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
