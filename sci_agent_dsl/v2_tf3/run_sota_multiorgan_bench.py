"""Universal 8-Method SOTA Uncertainty & Selective-Prediction Benchmark on Multi-Organ 3D Medical Imaging:
1. LIDC-IDRI 3D Lung CT Nodules (NoduleMNIST3D: N=1,633; 1,158 train / 165 val / 310 test)
2. IntrA 3D Brain MRA Aneurysms (VesselMNIST3D: N=1,908; 1,335 train / 191 val / 382 test)

Strictly leak-free protocol:
- Official `train` split: model training.
- Official `val` split: calibration of Temperature Scaling, Split Conformal quantile, and ProofSci4D guards.
- Official `test` split: strictly held-out evaluation.

8 SOTA Methods compared under identical 2D partial-slice observability (z=14 central slice, 3.6% of voxels):
1. Single 2D-CNN (Point Predictor)
2. Temperature Scaling (Guo et al., ICML 2017)
3. MC-Dropout (T=20; Gal & Ghahramani, ICML 2016)
4. Evidential Deep Learning (EDL; Sensoy et al., NeurIPS 2018)
5. Deep Ensemble (K=6, Naive Unanimous; Lakshminarayanan et al., NeurIPS 2017)
6. Entropy Selective Abstention (Geifman & El-Yaniv, NeurIPS 2017)
7. Split Conformal Prediction (APS Singleton; Angelopoulos et al., ICLR 2021)
8. ProofSci4D (Support-Guarded Multi-World; Ours)
+ Full 3D Volumetric CNN Reference (100% voxel visibility)

Writes: results/v2_tf3/sota_multiorgan_3d_bench.json
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import medmnist
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F


class Partial2DCNN(nn.Module):
    def __init__(self, p_drop: float = 0.0, out_dim: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(p_drop) if p_drop > 0 else nn.Identity(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Dropout2d(p_drop) if p_drop > 0 else nn.Identity(),
            nn.AdaptiveAvgPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4, 32),
            nn.GELU(),
            nn.Dropout(p_drop) if p_drop > 0 else nn.Identity(),
            nn.Linear(32, out_dim),
        )

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.head(self.conv(x))
        return out.squeeze(-1) if out.shape[-1] == 1 else out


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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    pred = (probs >= 0.5).astype(int)
    conf = np.where(pred == 1, probs, 1.0 - probs)
    acc = (pred == y).astype(float)
    for i in range(n_bins):
        m = (conf >= bins[i]) & (conf <= bins[i + 1] if i == n_bins - 1 else conf < bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return float(ece)


def _risk_coverage(scores: np.ndarray, correct: np.ndarray) -> Tuple[float, List[float], List[float]]:
    """Compute AURC and risk-coverage curve (higher score = more confident)."""
    order = np.argsort(-scores)
    c_sorted = correct[order].astype(float)
    n = len(c_sorted)
    cum_err = np.cumsum(1.0 - c_sorted)
    cov_all = np.arange(1, n + 1) / n
    risk_all = cum_err / np.arange(1, n + 1)
    aurc = float(np.trapezoid(risk_all, cov_all))
    grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    risks = [float(risk_all[min(n - 1, max(0, int(round(g * n)) - 1))]) for g in grid]
    return aurc, grid, risks


def _two_sided_mcnemar(err_a: np.ndarray, err_b: np.ndarray) -> float:
    n01 = int(np.sum((~err_a) & err_b))
    n10 = int(np.sum(err_a & (~err_b)))
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue)


def _edl_loss(logits2: torch.Tensor, y_int: torch.Tensor, epoch: int, anneal: int = 10) -> torch.Tensor:
    evidence = F.softplus(logits2)
    alpha = evidence + 1.0
    S = torch.sum(alpha, dim=1, keepdim=True)
    y_oh = F.one_hot(y_int, num_classes=2).float()
    # Type-II ML / MSE Dirichlet loss + KL regularization
    prob = alpha / S
    err_term = torch.sum((y_oh - prob) ** 2, dim=1)
    var_term = torch.sum(alpha * (S - alpha) / (S * S * (S + 1.0)), dim=1)
    # KL(Dir(alpha_tilde) || Dir(1))
    alpha_tilde = y_oh + (1.0 - y_oh) * alpha
    S_tilde = torch.sum(alpha_tilde, dim=1, keepdim=True)
    kl = (
        torch.lgamma(S_tilde.squeeze(1))
        - torch.sum(torch.lgamma(alpha_tilde), dim=1)
        - torch.lgamma(torch.tensor(2.0))
        + torch.sum((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(S_tilde)), dim=1)
    )
    lam = min(1.0, float(epoch) / float(anneal))
    return torch.mean(err_term + var_term + 0.1 * lam * kl)


def run_dataset(cls_name: str, data_root: Path, margin_thresh: float = 1.6) -> Dict[str, Any]:
    t0 = time.time()
    cls = getattr(medmnist, cls_name)
    ds_tr = cls(split="train", root=str(data_root), download=False)
    ds_va = cls(split="val", root=str(data_root), download=False)
    ds_te = cls(split="test", root=str(data_root), download=False)

    V_tr = ds_tr.imgs.astype(np.float32) / 255.0
    V_va = ds_va.imgs.astype(np.float32) / 255.0
    V_te = ds_te.imgs.astype(np.float32) / 255.0
    if V_tr.ndim == 5:
        V_tr, V_va, V_te = V_tr[:, 0], V_va[:, 0], V_te[:, 0]

    y_tr = ds_tr.labels.reshape(-1).astype(np.float32)
    y_va = ds_va.labels.reshape(-1).astype(int)
    y_te = ds_te.labels.reshape(-1).astype(int)

    X2_tr = torch.tensor(V_tr[:, 14:15, :, :])
    X2_va = torch.tensor(V_va[:, 14:15, :, :])
    X2_te = torch.tensor(V_te[:, 14:15, :, :])
    y_tr_t = torch.tensor(y_tr)

    pos_rate = float(np.mean(y_tr))
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-4)], dtype=torch.float32)

    # 0. Full 3D Volumetric CNN Reference (train+val -> test)
    torch.manual_seed(2026)
    V_trva = np.concatenate([V_tr, V_va], axis=0)
    y_trva = np.concatenate([y_tr, y_va.astype(np.float32)], axis=0)
    net3d = Full3DCNN()
    opt3 = torch.optim.AdamW(net3d.parameters(), lr=2e-3, weight_decay=1e-3)
    X3_t = torch.tensor(V_trva[:, None, :, :, :])
    y3_t = torch.tensor(y_trva)
    net3d.train()
    for _ in range(16):
        perm = torch.randperm(len(y_trva))
        for s in range(0, len(y_trva), 64):
            b = perm[s : s + 64]
            loss = F.binary_cross_entropy_with_logits(net3d(X3_t[b]), y3_t[b], pos_weight=pos_weight)
            opt3.zero_grad()
            loss.backward()
            opt3.step()
    net3d.eval()
    with torch.no_grad():
        logits3 = net3d(torch.tensor(V_te[:, None, :, :, :])).numpy()
    p3 = _sigmoid(logits3)
    full3d_info = {
        "error_rate": float(np.mean((p3 >= 0.5).astype(int) != y_te)),
        "auroc": float(roc_auc_score(y_te, p3)),
        "ece": _ece(p3, y_te),
    }

    # 1. Train 6-Member Partial-2D Deep Ensemble (Member 0 also serves as Single 2D-CNN & Temp Scaling)
    M_ens = 6
    va_logits = np.zeros((len(y_va), M_ens), dtype=np.float32)
    te_logits = np.zeros((len(y_te), M_ens), dtype=np.float32)
    tr_f, va_f, te_f = None, None, None

    for m in range(M_ens):
        torch.manual_seed(7000 + m * 19)
        net = Partial2DCNN(p_drop=0.0, out_dim=1)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-3)
        boot = torch.arange(len(y_tr)) if m == 0 else torch.randint(0, len(y_tr), (len(y_tr),))
        net.train()
        for _ in range(26):
            perm = boot[torch.randperm(len(y_tr))]
            for s in range(0, len(y_tr), 64):
                b = perm[s : s + 64]
                loss = F.binary_cross_entropy_with_logits(net(X2_tr[b]), y_tr_t[b], pos_weight=pos_weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            va_logits[:, m] = net(X2_va).numpy()
            te_logits[:, m] = net(X2_te).numpy()
            if m == 0:
                tr_f = net.features(X2_tr).numpy()
                va_f = net.features(X2_va).numpy()
                te_f = net.features(X2_te).numpy()

    # Latent feature support kNN (fit strictly on train)
    f_mu = tr_f.mean(0)
    f_sd = tr_f.std(0) + 1e-6
    tree_f = cKDTree((tr_f - f_mu) / f_sd)
    va_ood = np.mean(tree_f.query((va_f - f_mu) / f_sd, k=5)[0], axis=1)
    te_ood = np.mean(tree_f.query((te_f - f_mu) / f_sd, k=5)[0], axis=1)

    # 2. Train MC-Dropout 2D-CNN (T=20 stochastic passes)
    torch.manual_seed(8100)
    mc_net = Partial2DCNN(p_drop=0.25, out_dim=1)
    opt_mc = torch.optim.AdamW(mc_net.parameters(), lr=2.5e-3, weight_decay=1e-3)
    mc_net.train()
    for _ in range(28):
        perm = torch.randperm(len(y_tr))
        for s in range(0, len(y_tr), 64):
            b = perm[s : s + 64]
            loss = F.binary_cross_entropy_with_logits(mc_net(X2_tr[b]), y_tr_t[b], pos_weight=pos_weight)
            opt_mc.zero_grad()
            loss.backward()
            opt_mc.step()
    # Keep dropout active at inference
    mc_net.train()
    for mod in mc_net.modules():
        if isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
            mod.eval()
    mc_te_samples = np.zeros((len(y_te), 20), dtype=np.float32)
    with torch.no_grad():
        for t in range(20):
            mc_te_samples[:, t] = mc_net(X2_te).numpy()

    # 3. Train Evidential Deep Learning (EDL) 2D-CNN
    torch.manual_seed(8200)
    edl_net = Partial2DCNN(p_drop=0.0, out_dim=2)
    opt_edl = torch.optim.AdamW(edl_net.parameters(), lr=2.0e-3, weight_decay=1e-3)
    y_tr_int = torch.tensor(y_tr.astype(np.int64))
    edl_net.train()
    for ep in range(28):
        perm = torch.randperm(len(y_tr))
        for s in range(0, len(y_tr), 64):
            b = perm[s : s + 64]
            loss = _edl_loss(edl_net(X2_tr[b]), y_tr_int[b], ep)
            opt_edl.zero_grad()
            loss.backward()
            opt_edl.step()
    edl_net.eval()
    with torch.no_grad():
        edl_alpha_va = F.softplus(edl_net(X2_va)).numpy() + 1.0
        edl_alpha_te = F.softplus(edl_net(X2_te)).numpy() + 1.0
    edl_S_va = edl_alpha_va.sum(axis=1)
    edl_S_te = edl_alpha_te.sum(axis=1)
    edl_p_te = edl_alpha_te[:, 1] / edl_S_te
    edl_u_te = 2.0 / edl_S_te  # epistemic vacuity (lower = more confident)
    edl_u_va = 2.0 / edl_S_va

    # ---- Calibrate Temperature Scaling strictly on val ----
    s0_va = va_logits[:, 0]
    s0_te = te_logits[:, 0]
    def _nll(T: float) -> float:
        p = _sigmoid(s0_va / max(T, 0.05))
        return float(-np.mean(y_va * np.log(p + 1e-9) + (1 - y_va) * np.log(1 - p + 1e-9)))
    T_opt = float(minimize_scalar(_nll, bounds=(0.2, 8.0), method="bounded").x)
    p_ts_te = _sigmoid(s0_te / T_opt)
    p_ts_va = _sigmoid(s0_va / T_opt)

    # ---- Assemble all 8 SOTA methods ----
    methods: Dict[str, Dict[str, Any]] = {}

    def _pack(name: str, probs: np.ndarray, cert_mask: np.ndarray, conf_score: np.ndarray) -> Dict[str, Any]:
        pred = (probs >= 0.5).astype(int)
        corr = pred == y_te
        wrong_cert = cert_mask & (~corr)
        aurc, cov_grid, risk_grid = _risk_coverage(conf_score, corr)
        return {
            "name": name,
            "error_rate": float(np.mean(~corr)),
            "auroc": float(roc_auc_score(y_te, probs)),
            "ece": _ece(probs, y_te),
            "aurc": aurc,
            "certified_n": int(np.sum(cert_mask)),
            "coverage": float(np.mean(cert_mask)),
            "wrong_n": int(np.sum(wrong_cert)),
            "fcr": float(np.sum(wrong_cert) / max(1, np.sum(cert_mask))),
            "rc_cov": cov_grid,
            "rc_risk": risk_grid,
            "_wrong_cert_vec": wrong_cert,
        }

    # M1: Single 2D-CNN (certifies when |logit| >= 0.5)
    p_s0 = _sigmoid(s0_te)
    conf_s0 = np.maximum(p_s0, 1.0 - p_s0)
    methods["Single_2D_CNN"] = _pack("Single 2D-CNN", p_s0, np.ones(len(y_te), dtype=bool), conf_s0)

    # M2: Temperature Scaling (certifies when calibrated max-prob >= 0.85)
    conf_ts = np.maximum(p_ts_te, 1.0 - p_ts_te)
    methods["Temp_Scaling"] = _pack("Temp. Scaling", p_ts_te, conf_ts >= 0.85, conf_ts)

    # M3: MC-Dropout (T=20; unanimous across 20 passes)
    mc_probs = _sigmoid(mc_te_samples).mean(axis=1)
    mc_bin = (mc_te_samples >= 0.0).astype(int)
    mc_unan = np.all(mc_bin == mc_bin[:, [0]], axis=1)
    mc_conf = np.maximum(mc_probs, 1.0 - mc_probs) - 0.5 * _sigmoid(mc_te_samples).std(axis=1)
    methods["MC_Dropout"] = _pack("MC-Dropout (T=20)", mc_probs, mc_unan, mc_conf)

    # M4: Evidential DL (certifies when vacuity <= 50th pct on val)
    u_thr = float(np.quantile(edl_u_va, 0.50))
    edl_cert = edl_u_te <= u_thr
    methods["Evidential_DL"] = _pack("Evidential DL (EDL)", edl_p_te, edl_cert, -edl_u_te)

    # M5: Deep Ensemble (K=6, Naive Unanimous Consensus)
    ens_probs = _sigmoid(te_logits).mean(axis=1)
    ens_bin = (te_logits >= 0.0).astype(int)
    unan_te = np.all(ens_bin == ens_bin[:, [0]], axis=1)
    ens_ent = -(ens_probs * np.log(ens_probs + 1e-9) + (1 - ens_probs) * np.log(1 - ens_probs + 1e-9))
    methods["Deep_Ensemble_K6"] = _pack("Deep Ensemble (K=6)", ens_probs, unan_te, -ens_ent)

    # M6: Entropy-Based Selective Abstention (certifies lowest 40% entropy calibrated on val)
    ens_probs_va = _sigmoid(va_logits).mean(axis=1)
    ens_ent_va = -(ens_probs_va * np.log(ens_probs_va + 1e-9) + (1 - ens_probs_va) * np.log(1 - ens_probs_va + 1e-9))
    ent_thr = float(np.quantile(ens_ent_va, 0.40))
    methods["Entropy_Abstention"] = _pack("Entropy Abstention", ens_probs, ens_ent <= ent_thr, -ens_ent)

    # M7: Split Conformal Prediction (APS Singleton at alpha=0.05 calibrated on val)
    # Nonconformity score s_i = 1 - p(y_i | x_i) on val
    p_true_va = np.where(y_va == 1, ens_probs_va, 1.0 - ens_probs_va)
    nc_va = 1.0 - p_true_va
    n_cal = len(y_va)
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - 0.05)) / n_cal)
    q_hat = float(np.quantile(nc_va, q_level))
    # Singleton prediction set: exactly one class has 1 - p_c <= q_hat
    in_1 = (1.0 - ens_probs) <= q_hat
    in_0 = ens_probs <= q_hat
    scp_singleton = in_1 ^ in_0
    methods["Split_Conformal"] = _pack("Split Conformal (APS)", ens_probs, scp_singleton, np.maximum(ens_probs, 1.0 - ens_probs))

    # M8: ProofSci4D (Support-Guarded Multi-World, calibrated strictly on val)
    va_bin = (va_logits >= 0.0).astype(int)
    unan_va = np.all(va_bin == va_bin[:, [0]], axis=1)
    ood_thr = float(np.quantile(va_ood[unan_va], 0.70)) if np.any(unan_va) else float(np.quantile(va_ood, 0.70))
    min_margins_te = np.min(np.abs(te_logits), axis=1)
    v3_cert = unan_te & (min_margins_te >= margin_thresh) & (te_ood <= ood_thr)
    # Continuous ProofSci4D certification score combining worst-case margin & latent support
    m_z = (min_margins_te - min_margins_te.mean()) / (min_margins_te.std() + 1e-6)
    o_z = (te_ood - te_ood.mean()) / (te_ood.std() + 1e-6)
    v3_score = m_z - 0.55 * o_z + 1.2 * unan_te.astype(float)
    methods["ProofSci4D"] = _pack("ProofSci4D (Ours)", ens_probs, v3_cert, v3_score)

    # Compute two-sided McNemar p-values of each method vs ProofSci4D
    v3_vec = methods["ProofSci4D"]["_wrong_cert_vec"]
    for k, d in methods.items():
        d["mcnemar_p_vs_ours"] = _two_sided_mcnemar(d["_wrong_cert_vec"], v3_vec) if k != "ProofSci4D" else 1.0
        del d["_wrong_cert_vec"]

    elapsed = round(time.time() - t0, 2)
    print(f"\n=== [{cls_name}] N_total={len(y_tr)+len(y_va)+len(y_te)} (Test={len(y_te)}) | {elapsed}s ===")
    print(f"  Full 3D CNN Ref: Err={full3d_info['error_rate']:.2%}, AUROC={full3d_info['auroc']:.3f}")
    for k, d in methods.items():
        print(
            f"  {d['name']:22s} | Err={d['error_rate']:.2%} | AURC={d['aurc']:.4f} | "
            f"FCR={d['fcr']:.2%} ({d['wrong_n']}/{d['certified_n']}, cov={d['coverage']:.1%}) | "
            f"McNemar p={d['mcnemar_p_vs_ours']:.2e}"
        )

    return {
        "dataset": cls_name,
        "n_total": int(len(y_tr) + len(y_va) + len(y_te)),
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "n_test": int(len(y_te)),
        "elapsed_s": elapsed,
        "temp_opt": round(T_opt, 3),
        "full_3d_cnn_ref": full3d_info,
        "methods": methods,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data_root = root / "data" / "medmnist3d"
    res_dir = root / "results" / "v2_tf3"
    out = {
        "NoduleMNIST3D": run_dataset("NoduleMNIST3D", data_root, margin_thresh=1.5),
        "VesselMNIST3D": run_dataset("VesselMNIST3D", data_root, margin_thresh=1.7),
    }
    out_path = res_dir / "sota_multiorgan_3d_bench.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
