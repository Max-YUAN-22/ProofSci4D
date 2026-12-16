"""PyTorch 3D Deep Learning Baselines on ToothFairy3 (521 Strictly Unseen CBCT Hemijaws).

Implements two modern 5-fold patient-grouped deep neural 3D root predictors in PyTorch:
1. Deep_3D_CVAE: Conditional Point-Cloud Variational Autoencoder p_theta(X_root | z, Y_crown)
   with 24-D latent space, evaluated at posterior mean (z=0) and K in {6, 12, 24} sampled worlds.
2. Deep_3D_Ensemble: 6-member Deep Ensemble (Lakshminarayanan et al., 2017) with independent
   weight initializations and stochastic training, evaluated at ensemble mean and unanimous
   6-member consensus.

All models enforce strict zero same-patient leakage and immutable 5 mm visible crowns.
Writes: results/v2_tf3/tf3_deep_3d_baselines_n521.json
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import time
from typing import Any, Dict, List

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import binomtest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sci_agent_dsl.v2_tf3.counterfactual import _crown_signature
from sci_agent_dsl.v2_tf3.independent_geom import truncate_crown_mm
from sci_agent_dsl.v2_tf3.recon_vs_decision_bench import (
    _canonical_root_relative,
    _root_only,
    bidirectional_chamfer_mm,
)

PILOT_SCANS = {"F_016", "F_051", "P_114", "P_433", "S_0026"}


def _two_sided_mcnemar(err_a: List[bool], err_b: List[bool]) -> Dict[str, Any]:
    n01 = sum((not a) and b for a, b in zip(err_a, err_b))
    n10 = sum(a and (not b) for a, b in zip(err_a, err_b))
    p = float(binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue) if (n01 + n10) > 0 else 1.0
    return {"n01": n01, "n10": n10, "p_two_sided": p}


def _rich_crown_features(h: Dict[str, Any], depth_mm: float = 5.0) -> np.ndarray:
    """Extract 18-D strictly visible 5 mm crown geometric features (canonical L-side)."""
    m1_pts = truncate_crown_mm(h["m1"].surface_mm, depth_mm).copy()
    m2_pts = truncate_crown_mm(h["m2"].surface_mm, depth_mm).copy()
    if h["side"] == "R":
        cx = 0.5 * (float(np.mean(m1_pts[:, 0])) + float(np.mean(m2_pts[:, 0])))
        m1_pts[:, 0] = 2.0 * cx - m1_pts[:, 0]
        m2_pts[:, 0] = 2.0 * cx - m2_pts[:, 0]

    sig1 = _crown_signature(h["m1"], depth_mm)
    sig2 = _crown_signature(h["m2"], depth_mm)
    c1 = np.mean(m1_pts, axis=0)
    c2 = np.mean(m2_pts, axis=0)
    rel_c = c2 - c1
    sd1 = np.std(m1_pts, axis=0)
    sd2 = np.std(m2_pts, axis=0)
    z_top_diff = np.array([h["m1"].z_top - h["m2"].z_top, float(len(m1_pts)) / 1000.0, float(len(m2_pts)) / 1000.0])
    return np.concatenate([sig1, sig2, rel_c, sd1, sd2, z_top_diff]).astype(np.float32)


class ConditionalPointVAE(nn.Module):
    def __init__(self, cond_dim: int, out_dim: int = 1536, latent_dim: int = 24):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Linear(out_dim + cond_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, out_dim),
        )

    def forward(self, y: torch.Tensor, x_cond: torch.Tensor):
        h = self.enc(torch.cat([y, x_cond], dim=-1))
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), -6.0, 2.0)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        recon = self.dec(torch.cat([z, x_cond], dim=-1))
        return recon, mu, logvar

    def decode(self, z: torch.Tensor, x_cond: torch.Tensor) -> torch.Tensor:
        return self.dec(torch.cat([z, x_cond], dim=-1))


class DeepRootRegressor(nn.Module):
    def __init__(self, cond_dim: int, out_dim: int = 1536):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, out_dim),
        )

    def forward(self, x_cond: torch.Tensor) -> torch.Tensor:
        return self.net(x_cond)


def main() -> None:
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running PyTorch 3D Deep Baselines on device: {device}")

    root = Path(__file__).resolve().parents[2]
    res_dir = root / "results" / "v2_tf3"
    cache_pkl = root / "data" / "toothfairy3" / "hemijaws_527_cache.pkl"

    with cache_pkl.open("rb") as f:
        all_hjs: List[Dict[str, Any]] = pickle.load(f)
    records_5mm = [
        json.loads(l)
        for l in (res_dir / "tf3_full527_5mm_records.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rec_map = {(r["scan_id"], r["side"]): r for r in records_5mm}

    n_pts = 256
    Y_joint = np.stack(
        [
            np.concatenate(
                [
                    _canonical_root_relative(h["m1"], 5.0, n_pts).reshape(-1),
                    _canonical_root_relative(h["m2"], 5.0, n_pts).reshape(-1),
                ]
            )
            for h in all_hjs
        ],
        axis=0,
    ).astype(np.float32)  # (529, 1536)
    X_crown = np.stack([_rich_crown_features(h, 5.0) for h in all_hjs], axis=0)  # (529, 18)
    cond_dim = X_crown.shape[1]

    canal_trees = {(h["scan_id"], h["side"]): cKDTree(h["canal_mm"]) for h in all_hjs}

    unique_scans = sorted({h["scan_id"] for h in all_hjs})
    scan_to_fold = {sid: i % 5 for i, sid in enumerate(unique_scans)}

    K_cvae_max = 24
    M_ens = 6

    cvae_cases: List[Dict[str, Any]] = []
    ens_cases: List[Dict[str, Any]] = []

    for fold in range(5):
        te_idx = [i for i, h in enumerate(all_hjs) if scan_to_fold[h["scan_id"]] == fold]
        tr_idx = [i for i, h in enumerate(all_hjs) if scan_to_fold[h["scan_id"]] != fold]

        x_mu = X_crown[tr_idx].mean(axis=0)
        x_sd = X_crown[tr_idx].std(axis=0) + 1e-6
        y_mu = Y_joint[tr_idx].mean(axis=0)
        y_sd = Y_joint[tr_idx].std(axis=0) + 1e-6

        X_tr_t = torch.tensor((X_crown[tr_idx] - x_mu) / x_sd, device=device)
        Y_tr_t = torch.tensor((Y_joint[tr_idx] - y_mu) / y_sd, device=device)

        # ---- 1. Train PyTorch Conditional 3D Point-VAE ----
        torch.manual_seed(2026 + fold)
        cvae = ConditionalPointVAE(cond_dim=cond_dim, out_dim=Y_joint.shape[1], latent_dim=24).to(device)
        opt = torch.optim.AdamW(cvae.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=180)
        cvae.train()
        for ep in range(180):
            perm = torch.randperm(len(tr_idx), device=device)
            beta = min(0.05, 0.05 * (ep + 1) / 40.0)
            for s in range(0, len(tr_idx), 64):
                b = perm[s : s + 64]
                recon, mu, logvar = cvae(Y_tr_t[b], X_tr_t[b])
                loss_rec = F.mse_loss(recon, Y_tr_t[b])
                loss_kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                loss = loss_rec + beta * loss_kl
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        cvae.eval()

        # ---- 2. Train 6-Member PyTorch 3D Deep Ensemble ----
        ens_models: List[DeepRootRegressor] = []
        for m in range(M_ens):
            torch.manual_seed(1000 + fold * 100 + m)
            net = DeepRootRegressor(cond_dim=cond_dim, out_dim=Y_joint.shape[1]).to(device)
            opt_e = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-3)
            sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=150)
            # Bootstrap training indices for genuine ensemble diversity
            boot = torch.randint(0, len(tr_idx), (len(tr_idx),), device=device)
            net.train()
            for _ in range(150):
                perm = boot[torch.randperm(len(tr_idx), device=device)]
                for s in range(0, len(tr_idx), 64):
                    b = perm[s : s + 64]
                    pred = net(X_tr_t[b])
                    loss_e = F.mse_loss(pred, Y_tr_t[b])
                    opt_e.zero_grad()
                    loss_e.backward()
                    opt_e.step()
                sched_e.step()
            net.eval()
            ens_models.append(net)

        # ---- Evaluate on strictly unseen hemijaws in this fold ----
        with torch.no_grad():
            for idx in te_idx:
                h = all_hjs[idx]
                sid, side = h["scan_id"], h["side"]
                if sid in PILOT_SCANS:
                    continue
                key = (sid, side)
                rec = rec_map[key]
                gt_closer = rec["gt_closer"]
                c_tree = canal_trees[key]

                cr1 = truncate_crown_mm(h["m1"].surface_mm, 5.0)
                cr2 = truncate_crown_mm(h["m2"].surface_mm, 5.0)
                d1_cr = float(np.min(c_tree.query(cr1, k=1)[0]))
                d2_cr = float(np.min(c_tree.query(cr2, k=1)[0]))
                off1 = np.array([float(np.mean(cr1[:, 0])), float(np.mean(cr1[:, 1])), h["m1"].z_top])
                off2 = np.array([float(np.mean(cr2[:, 0])), float(np.mean(cr2[:, 1])), h["m2"].z_top])
                sign_x = -1.0 if side == "R" else 1.0

                gt_r1 = _root_only(h["m1"].surface_mm, h["m1"].z_top, 5.0)
                gt_r2 = _root_only(h["m2"].surface_mm, h["m2"].z_top, 5.0)

                x_te_t = torch.tensor((X_crown[idx] - x_mu) / x_sd, device=device).unsqueeze(0)

                def _batch_eval_deltas(Y_raw: np.ndarray) -> List[float]:
                    K = Y_raw.shape[0]
                    r1 = Y_raw[:, : n_pts * 3].reshape(K, n_pts, 3).copy()
                    r2 = Y_raw[:, n_pts * 3 :].reshape(K, n_pts, 3).copy()
                    r1[:, :, 0] *= sign_x
                    r2[:, :, 0] *= sign_x
                    r1 += off1[None, None, :]
                    r2 += off2[None, None, :]
                    d1 = np.minimum(d1_cr, np.min(c_tree.query(r1.reshape(-1, 3), k=1, workers=-1)[0].reshape(K, n_pts), axis=1))
                    d2 = np.minimum(d2_cr, np.min(c_tree.query(r2.reshape(-1, 3), k=1, workers=-1)[0].reshape(K, n_pts), axis=1))
                    return [float(x) for x in (d1 - d2)]

                def _chamfer_pair(y_vec: np.ndarray) -> float:
                    r1 = y_vec[: n_pts * 3].reshape(n_pts, 3).copy()
                    r2 = y_vec[n_pts * 3 :].reshape(n_pts, 3).copy()
                    r1[:, 0] *= sign_x
                    r2[:, 0] *= sign_x
                    r1 += off1
                    r2 += off2
                    return 0.5 * (bidirectional_chamfer_mm(r1, gt_r1) + bidirectional_chamfer_mm(r2, gt_r2))

                # --- CVAE inference ---
                z_zero = torch.zeros((1, cvae.latent_dim), device=device)
                y_cvae_mu = (cvae.decode(z_zero, x_te_t).cpu().numpy()[0] * y_sd + y_mu)
                ch_cvae = _chamfer_pair(y_cvae_mu)
                d_cvae_mu = _batch_eval_deltas(y_cvae_mu[None, :])[0]

                torch.manual_seed(9000 + idx)
                z_samp = torch.randn((K_cvae_max, cvae.latent_dim), device=device)
                x_rep = x_te_t.repeat(K_cvae_max, 1)
                y_cvae_samps = cvae.decode(z_samp, x_rep).cpu().numpy() * y_sd[None, :] + y_mu[None, :]
                cvae_deltas = _batch_eval_deltas(y_cvae_samps)
                cvae_preds = ["M1" if d < 0 else "M2" for d in cvae_deltas]

                cvae_cases.append(
                    {
                        "gt_closer": gt_closer,
                        "chamfer_mm": ch_cvae,
                        "delta_mu": d_cvae_mu,
                        "sample_deltas": cvae_deltas,
                        "sample_preds": cvae_preds,
                        "crown_closer": rec["crown_closer"],
                        "height_out_of_support": rec["height_out_of_support"],
                    }
                )

                # --- Deep Ensemble inference ---
                ens_preds_raw = np.stack(
                    [net(x_te_t).cpu().numpy()[0] * y_sd + y_mu for net in ens_models],
                    axis=0,
                )  # (6, 1536)
                ens_mean_vec = ens_preds_raw.mean(axis=0)
                ch_ens = _chamfer_pair(ens_mean_vec)
                d_ens_mu = _batch_eval_deltas(ens_mean_vec[None, :])[0]
                ens_deltas = _batch_eval_deltas(ens_preds_raw)
                ens_preds = ["M1" if d < 0 else "M2" for d in ens_deltas]

                ens_cases.append(
                    {
                        "gt_closer": gt_closer,
                        "chamfer_mm": ch_ens,
                        "delta_mu": d_ens_mu,
                        "sample_deltas": ens_deltas,
                        "sample_preds": ens_preds,
                        "crown_closer": rec["crown_closer"],
                        "height_out_of_support": rec["height_out_of_support"],
                    }
                )

        print(f"  Fold {fold + 1}/5 complete ({time.time() - t0:.1f}s elapsed)")

    n_unseen = len(cvae_cases)

    # Summarize CVAE
    cvae_pm_wrong = sum((("M1" if c["delta_mu"] < 0 else "M2") != c["gt_closer"]) for c in cvae_cases)
    cvae_by_k: Dict[str, Any] = {}
    cvae_k6_errs: List[bool] = []
    for K in [6, 12, 24]:
        u = w = 0
        errs: List[bool] = []
        for c in cvae_cases:
            ps = c["sample_preds"][:K]
            if len(set(ps)) == 1:
                u += 1
                is_e = ps[0] != c["gt_closer"]
                if is_e:
                    w += 1
                errs.append(is_e)
            else:
                errs.append(False)
        if K == 6:
            cvae_k6_errs = errs
        cvae_by_k[f"K={K}"] = {
            "unanimous": u,
            "coverage": u / n_unseen,
            "wrong": w,
            "fcr": w / u if u else 0.0,
            "overall_error": w / n_unseen,
        }

    # ProofSci4D V2 Guard on CVAE K=6 (margin >= 1.5mm + no crown conflict + in-support height)
    cvae_g_cert = cvae_g_wrong = 0
    cvae_g_errs: List[bool] = []
    for c in cvae_cases:
        ps = c["sample_preds"][:6]
        ds = c["sample_deltas"][:6]
        if (
            len(set(ps)) == 1
            and float(np.min(np.abs(ds))) >= 1.5
            and ps[0] == c["crown_closer"]
            and (not c["height_out_of_support"])
        ):
            cvae_g_cert += 1
            is_e = ps[0] != c["gt_closer"]
            if is_e:
                cvae_g_wrong += 1
            cvae_g_errs.append(is_e)
        else:
            cvae_g_errs.append(False)

    # Summarize Deep Ensemble (M=6)
    ens_pm_wrong = sum((("M1" if c["delta_mu"] < 0 else "M2") != c["gt_closer"]) for c in ens_cases)
    ens_u = ens_w = 0
    ens_u_errs: List[bool] = []
    ens_g_cert = ens_g_wrong = 0
    ens_g_errs: List[bool] = []
    for c in ens_cases:
        ps = c["sample_preds"]
        ds = c["sample_deltas"]
        if len(set(ps)) == 1:
            ens_u += 1
            is_e = ps[0] != c["gt_closer"]
            if is_e:
                ens_w += 1
            ens_u_errs.append(is_e)
            if float(np.min(np.abs(ds))) >= 1.5 and ps[0] == c["crown_closer"] and (not c["height_out_of_support"]):
                ens_g_cert += 1
                if is_e:
                    ens_g_wrong += 1
                ens_g_errs.append(is_e)
            else:
                ens_g_errs.append(False)
        else:
            ens_u_errs.append(False)
            ens_g_errs.append(False)

    summary = {
        "n_unseen_hemijaws": n_unseen,
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "Deep_3D_CVAE": {
            "mean_chamfer_mm": float(np.mean([c["chamfer_mm"] for c in cvae_cases])),
            "posterior_mean_error": cvae_pm_wrong / n_unseen,
            "posterior_mean_reliability": 1.0 - cvae_pm_wrong / n_unseen,
            "naive_consensus_by_K": cvae_by_k,
            "v2_guarded_K6": {
                "certified": cvae_g_cert,
                "coverage": cvae_g_cert / n_unseen,
                "wrong": cvae_g_wrong,
                "fcr": cvae_g_wrong / cvae_g_cert if cvae_g_cert else 0.0,
                "overall_error": cvae_g_wrong / n_unseen,
                "mcnemar_vs_naive_K6": _two_sided_mcnemar(cvae_k6_errs, cvae_g_errs),
            },
        },
        "Deep_3D_Ensemble_6": {
            "mean_chamfer_mm": float(np.mean([c["chamfer_mm"] for c in ens_cases])),
            "ensemble_mean_error": ens_pm_wrong / n_unseen,
            "ensemble_mean_reliability": 1.0 - ens_pm_wrong / n_unseen,
            "naive_unanimous_6": {
                "unanimous": ens_u,
                "coverage": ens_u / n_unseen,
                "wrong": ens_w,
                "fcr": ens_w / ens_u if ens_u else 0.0,
                "overall_error": ens_w / n_unseen,
            },
            "v2_guarded": {
                "certified": ens_g_cert,
                "coverage": ens_g_cert / n_unseen,
                "wrong": ens_g_wrong,
                "fcr": ens_g_wrong / ens_g_cert if ens_g_cert else 0.0,
                "overall_error": ens_g_wrong / n_unseen,
                "mcnemar_vs_naive": _two_sided_mcnemar(ens_u_errs, ens_g_errs),
            },
        },
    }

    out_path = res_dir / "tf3_deep_3d_baselines_n521.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PyTorch 3D Deep Baselines complete!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
