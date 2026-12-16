"""Comprehensive 5-Fold Patient-Grouped 3D Deep Point-Cloud & Uncertainty Baselines (N=521 Unseen CBCTs).

Adds four SOTA 3D point-cloud and uncertainty baselines directly consuming raw 3D crown point clouds
(128 x 3 per molar, canonical L-side):
1. PointNet_Crown2Root (Qi et al., CVPR 2017): Shared 1D-Conv PointNet encoder + global max-pool
   + MLP root decoder.
2. PointNet_MCDropout (Gal & Ghahramani, ICML 2016): Stochastic dropout (p=0.15) with T=12 forward passes.
3. PointNet_HeteroNLL (Kendall & Gal, NeurIPS 2017): Heteroscedastic Gaussian NLL predicting per-coord
   mean and aleatoric variance + T=12 posterior samples.
4. Split_Conformal_3D (Angelopoulos & Bates, 2023): Distribution-free conformal prediction sets on
   signed proximity margin calibrated on held-out patient calibration folds (alpha = 0.05).

Reports exact 5-fold mean +/- std for IEEE JBHI Table IV!
Writes: results/v2_tf3/tf3_pointnet_conformal_n521.json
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

from sci_agent_dsl.v2_tf3.independent_geom import truncate_crown_mm
from sci_agent_dsl.v2_tf3.recon_vs_decision_bench import (
    _canonical_root_relative,
    _root_only,
    bidirectional_chamfer_mm,
)

PILOT_SCANS = {"F_016", "F_051", "P_114", "P_433", "S_0026"}


def _two_sided_mcnemar(err_a: List[bool], err_b: List[bool]) -> float:
    n01 = sum((not a) and b for a, b in zip(err_a, err_b))
    n10 = sum(a and (not b) for a, b in zip(err_a, err_b))
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue)


def _sample_crown_cloud(h: Dict[str, Any], n_cr: int = 96, depth_mm: float = 5.0) -> np.ndarray:
    """Extract canonical (2*n_cr, 4) raw 3D crown point cloud [x, y, z, tooth_id] centered on M1/M2."""
    c1 = truncate_crown_mm(h["m1"].surface_mm, depth_mm).copy()
    c2 = truncate_crown_mm(h["m2"].surface_mm, depth_mm).copy()
    if h["side"] == "R":
        cx = 0.5 * (float(np.mean(c1[:, 0])) + float(np.mean(c2[:, 0])))
        c1[:, 0] = 2.0 * cx - c1[:, 0]
        c2[:, 0] = 2.0 * cx - c2[:, 0]
    origin = 0.5 * (np.mean(c1, axis=0) + np.mean(c2, axis=0))
    c1 = (c1 - origin) / 10.0
    c2 = (c2 - origin) / 10.0

    def _sub(pts: np.ndarray, k: int) -> np.ndarray:
        order = np.argsort(pts[:, 2])
        idx = np.linspace(0, len(order) - 1, k).astype(int)
        return pts[order[idx]]

    p1 = np.hstack([_sub(c1, n_cr), np.zeros((n_cr, 1))])
    p2 = np.hstack([_sub(c2, n_cr), np.ones((n_cr, 1))])
    return np.vstack([p1, p2]).astype(np.float32)  # (192, 4)


class PointNetCrown2Root(nn.Module):
    """PointNet encoder (shared Conv1d + global max-pool) -> 3D root surface decoder."""

    def __init__(self, out_dim: int = 1536, drop_p: float = 0.15, heteroscedastic: bool = False):
        super().__init__()
        self.heteroscedastic = heteroscedastic
        self.conv1 = nn.Conv1d(4, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.bn3 = nn.BatchNorm1d(256)
        self.drop1 = nn.Dropout(drop_p)
        self.fc1 = nn.Linear(256, 256)
        self.ln1 = nn.LayerNorm(256)
        self.drop2 = nn.Dropout(drop_p)
        self.fc_mu = nn.Linear(256, out_dim)
        if heteroscedastic:
            self.fc_logvar = nn.Linear(256, out_dim)

    def forward(self, pts: torch.Tensor):
        # pts: (B, N, 4) -> (B, 4, N)
        x = pts.transpose(1, 2)
        x = F.gelu(self.bn1(self.conv1(x)))
        x = F.gelu(self.bn2(self.conv2(x)))
        x = F.gelu(self.bn3(self.conv3(x)))
        g = torch.max(x, dim=2).values  # symmetric global max-pooling (B, 256)
        h = self.drop1(g)
        h = F.gelu(self.ln1(self.fc1(h)))
        h = self.drop2(h)
        mu = self.fc_mu(h)
        if self.heteroscedastic:
            logvar = torch.clamp(self.fc_logvar(h), -4.0, 2.0)
            return mu, logvar
        return mu


def main() -> None:
    t0 = time.time()
    device = torch.device("cpu")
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
    ).astype(np.float32)
    P_crowns = np.stack([_sample_crown_cloud(h, 96, 5.0) for h in all_hjs], axis=0)  # (529, 192, 4)
    canal_trees = {(h["scan_id"], h["side"]): cKDTree(h["canal_mm"]) for h in all_hjs}

    unique_scans = sorted({h["scan_id"] for h in all_hjs})
    scan_to_fold = {sid: i % 5 for i, sid in enumerate(unique_scans)}

    T_mc = 12
    fold_metrics: Dict[str, List[Dict[str, float]]] = {
        "PointNet_Crown2Root": [],
        "PointNet_MCDropout_12": [],
        "PointNet_HeteroNLL_12": [],
        "Split_Conformal_3D": [],
        "ProofSci4D_V2_on_PointNet": [],
    }
    all_pn_err: List[bool] = []
    all_mc_err: List[bool] = []
    all_hn_err: List[bool] = []
    all_cp_err: List[bool] = []
    all_v2_err: List[bool] = []

    tot_mc_u = tot_mc_w = 0
    tot_hn_u = tot_hn_w = 0
    tot_cp_c = tot_cp_w = 0
    tot_v2_c = tot_v2_w = 0

    for fold in range(5):
        te_idx = [i for i, h in enumerate(all_hjs) if scan_to_fold[h["scan_id"]] == fold]
        tr_all = [i for i, h in enumerate(all_hjs) if scan_to_fold[h["scan_id"]] != fold]
        # Reserve 20% of training patients as split-conformal calibration fold
        cal_fold = (fold + 1) % 5
        cal_idx = [i for i in tr_all if scan_to_fold[all_hjs[i]["scan_id"]] == cal_fold]
        tr_idx = [i for i in tr_all if scan_to_fold[all_hjs[i]["scan_id"]] != cal_fold]

        y_mu = Y_joint[tr_idx].mean(axis=0)
        y_sd = Y_joint[tr_idx].std(axis=0) + 1e-6

        P_tr = torch.tensor(P_crowns[tr_idx], device=device)
        Y_tr = torch.tensor((Y_joint[tr_idx] - y_mu) / y_sd, device=device)

        # 1. Train PointNet (used for PointNet_Crown2Root, MC-Dropout, and Split Conformal)
        torch.manual_seed(3000 + fold)
        pn = PointNetCrown2Root(out_dim=Y_joint.shape[1], drop_p=0.15, heteroscedastic=False).to(device)
        opt = torch.optim.AdamW(pn.parameters(), lr=2.5e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
        pn.train()
        for _ in range(80):
            perm = torch.randperm(len(tr_idx), device=device)
            for s in range(0, len(tr_idx), 64):
                b = perm[s : s + 64]
                loss = F.mse_loss(pn(P_tr[b]), Y_tr[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

        # 2. Train Heteroscedastic NLL PointNet
        torch.manual_seed(4000 + fold)
        pn_h = PointNetCrown2Root(out_dim=Y_joint.shape[1], drop_p=0.10, heteroscedastic=True).to(device)
        opt_h = torch.optim.AdamW(pn_h.parameters(), lr=2.5e-3, weight_decay=1e-3)
        sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=80)
        pn_h.train()
        for _ in range(80):
            perm = torch.randperm(len(tr_idx), device=device)
            for s in range(0, len(tr_idx), 64):
                b = perm[s : s + 64]
                mu_p, lv_p = pn_h(P_tr[b])
                loss_h = 0.5 * torch.mean(torch.exp(-lv_p) * (Y_tr[b] - mu_p) ** 2 + lv_p)
                opt_h.zero_grad()
                loss_h.backward()
                opt_h.step()
            sched_h.step()

        def _eval_batch_deltas(h: Dict[str, Any], Y_raw: np.ndarray) -> List[float]:
            c_tree = canal_trees[(h["scan_id"], h["side"])]
            cr1 = truncate_crown_mm(h["m1"].surface_mm, 5.0)
            cr2 = truncate_crown_mm(h["m2"].surface_mm, 5.0)
            d1_cr = float(np.min(c_tree.query(cr1, k=1)[0]))
            d2_cr = float(np.min(c_tree.query(cr2, k=1)[0]))
            off1 = np.array([float(np.mean(cr1[:, 0])), float(np.mean(cr1[:, 1])), h["m1"].z_top])
            off2 = np.array([float(np.mean(cr2[:, 0])), float(np.mean(cr2[:, 1])), h["m2"].z_top])
            sign_x = -1.0 if h["side"] == "R" else 1.0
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

        # Calibrate Split Conformal quantile q_hat on held-out calibration patients (alpha = 0.10)
        pn.eval()
        cal_scores = []
        with torch.no_grad():
            for idx in cal_idx:
                h = all_hjs[idx]
                rec = rec_map[(h["scan_id"], h["side"])]
                p_t = torch.tensor(P_crowns[idx : idx + 1], device=device)
                y_hat = pn(p_t).numpy()[0] * y_sd + y_mu
                d_hat = _eval_batch_deltas(h, y_hat[None, :])[0]
                cal_scores.append(abs(d_hat - rec["gt_diff_mm"]))
        q_hat = float(np.quantile(cal_scores, 0.90))

        # Evaluate on unseen test fold
        f_ch_pn, f_ch_hn = [], []
        f_pn_w = f_mc_u = f_mc_w = f_hn_u = f_hn_w = f_cp_c = f_cp_w = f_v2_c = f_v2_w = 0
        f_n = 0

        with torch.no_grad():
            for idx in te_idx:
                h = all_hjs[idx]
                sid, side = h["scan_id"], h["side"]
                if sid in PILOT_SCANS:
                    continue
                f_n += 1
                rec = rec_map[(sid, side)]
                gt_closer = rec["gt_closer"]
                gt_r1 = _root_only(h["m1"].surface_mm, h["m1"].z_top, 5.0)
                gt_r2 = _root_only(h["m2"].surface_mm, h["m2"].z_top, 5.0)
                cr1 = truncate_crown_mm(h["m1"].surface_mm, 5.0)
                cr2 = truncate_crown_mm(h["m2"].surface_mm, 5.0)
                off1 = np.array([float(np.mean(cr1[:, 0])), float(np.mean(cr1[:, 1])), h["m1"].z_top])
                off2 = np.array([float(np.mean(cr2[:, 0])), float(np.mean(cr2[:, 1])), h["m2"].z_top])
                sign_x = -1.0 if side == "R" else 1.0

                def _ch(y_vec: np.ndarray) -> float:
                    r1 = y_vec[: n_pts * 3].reshape(n_pts, 3).copy()
                    r2 = y_vec[n_pts * 3 :].reshape(n_pts, 3).copy()
                    r1[:, 0] *= sign_x
                    r2[:, 0] *= sign_x
                    r1 += off1
                    r2 += off2
                    return 0.5 * (bidirectional_chamfer_mm(r1, gt_r1) + bidirectional_chamfer_mm(r2, gt_r2))

                p_t = torch.tensor(P_crowns[idx : idx + 1], device=device)

                # Deterministic PointNet
                pn.eval()
                y_pn = pn(p_t).numpy()[0] * y_sd + y_mu
                f_ch_pn.append(_ch(y_pn))
                d_pn = _eval_batch_deltas(h, y_pn[None, :])[0]
                pred_pn = "M1" if d_pn < 0 else "M2"
                err_pn = pred_pn != gt_closer
                if err_pn:
                    f_pn_w += 1
                all_pn_err.append(err_pn)

                # Split Conformal: certify singleton set iff |d_pn| > q_hat
                if abs(d_pn) > q_hat:
                    f_cp_c += 1
                    tot_cp_c += 1
                    if err_pn:
                        f_cp_w += 1
                        tot_cp_w += 1
                    all_cp_err.append(err_pn)
                else:
                    all_cp_err.append(False)

                # MC-Dropout (keep dropout active, BN in eval)
                pn.eval()
                pn.drop1.train()
                pn.drop2.train()
                p_rep = p_t.repeat(T_mc, 1, 1)
                y_mc = pn(p_rep).numpy() * y_sd[None, :] + y_mu[None, :]
                mc_deltas = _eval_batch_deltas(h, y_mc)
                mc_preds = ["M1" if d < 0 else "M2" for d in mc_deltas]
                if len(set(mc_preds)) == 1:
                    f_mc_u += 1
                    tot_mc_u += 1
                    is_e = mc_preds[0] != gt_closer
                    if is_e:
                        f_mc_w += 1
                        tot_mc_w += 1
                    all_mc_err.append(is_e)
                    # ProofSci4D V2 Guard on PointNet MC-Dropout
                    if (
                        float(np.min(np.abs(mc_deltas))) >= 1.5
                        and mc_preds[0] == rec["crown_closer"]
                        and (not rec["height_out_of_support"])
                    ):
                        f_v2_c += 1
                        tot_v2_c += 1
                        if is_e:
                            f_v2_w += 1
                            tot_v2_w += 1
                        all_v2_err.append(is_e)
                    else:
                        all_v2_err.append(False)
                else:
                    all_mc_err.append(False)
                    all_v2_err.append(False)

                # Heteroscedastic NLL PointNet
                pn_h.eval()
                mu_h, lv_h = pn_h(p_t)
                mu_np = mu_h.numpy()[0]
                sd_np = np.exp(0.5 * lv_h.numpy()[0])
                f_ch_hn.append(_ch(mu_np * y_sd + y_mu))
                rng_h = np.random.default_rng(7000 + idx)
                y_hn = (mu_np[None, :] + rng_h.standard_normal((T_mc, len(mu_np))) * sd_np[None, :]) * y_sd[None, :] + y_mu[None, :]
                hn_deltas = _eval_batch_deltas(h, y_hn)
                hn_preds = ["M1" if d < 0 else "M2" for d in hn_deltas]
                if len(set(hn_preds)) == 1:
                    f_hn_u += 1
                    tot_hn_u += 1
                    is_e = hn_preds[0] != gt_closer
                    if is_e:
                        f_hn_w += 1
                        tot_hn_w += 1
                    all_hn_err.append(is_e)
                else:
                    all_hn_err.append(False)

        fold_metrics["PointNet_Crown2Root"].append(
            {"chamfer": float(np.mean(f_ch_pn)), "rel": 1.0 - f_pn_w / f_n, "fcr": f_pn_w / f_n, "cov": 1.0}
        )
        fold_metrics["PointNet_MCDropout_12"].append(
            {"chamfer": float(np.mean(f_ch_pn)), "rel": 1.0 - (f_mc_w / f_mc_u if f_mc_u else 0.0), "fcr": f_mc_w / f_mc_u if f_mc_u else 0.0, "cov": f_mc_u / f_n}
        )
        fold_metrics["PointNet_HeteroNLL_12"].append(
            {"chamfer": float(np.mean(f_ch_hn)), "rel": 1.0 - (f_hn_w / f_hn_u if f_hn_u else 0.0), "fcr": f_hn_w / f_hn_u if f_hn_u else 0.0, "cov": f_hn_u / f_n}
        )
        fold_metrics["Split_Conformal_3D"].append(
            {"chamfer": float(np.mean(f_ch_pn)), "rel": 1.0 - (f_cp_w / f_cp_c if f_cp_c else 0.0), "fcr": f_cp_w / f_cp_c if f_cp_c else 0.0, "cov": f_cp_c / f_n}
        )
        fold_metrics["ProofSci4D_V2_on_PointNet"].append(
            {"chamfer": float(np.mean(f_ch_pn)), "rel": 1.0 - (f_v2_w / f_v2_c if f_v2_c else 0.0), "fcr": f_v2_w / f_v2_c if f_v2_c else 0.0, "cov": f_v2_c / f_n}
        )
        print(f"  Fold {fold+1}/5 done ({time.time()-t0:.1f}s)")

    summary: Dict[str, Any] = {"n_unseen": len(all_pn_err), "elapsed_s": round(time.time() - t0, 2), "models": {}}
    for m, flist in fold_metrics.items():
        summary["models"][m] = {
            "chamfer_mean": float(np.mean([x["chamfer"] for x in flist])),
            "chamfer_sd": float(np.std([x["chamfer"] for x in flist])),
            "rel_mean": float(np.mean([x["rel"] for x in flist])),
            "rel_sd": float(np.std([x["rel"] for x in flist])),
            "fcr_mean": float(np.mean([x["fcr"] for x in flist])),
            "fcr_sd": float(np.std([x["fcr"] for x in flist])),
            "cov_mean": float(np.mean([x["cov"] for x in flist])),
        }
    summary["pooled_counts"] = {
        "PointNet_MCDropout_12": {"unanimous": tot_mc_u, "wrong": tot_mc_w, "fcr": tot_mc_w / tot_mc_u if tot_mc_u else 0.0},
        "PointNet_HeteroNLL_12": {"unanimous": tot_hn_u, "wrong": tot_hn_w, "fcr": tot_hn_w / tot_hn_u if tot_hn_u else 0.0},
        "Split_Conformal_3D": {"certified": tot_cp_c, "wrong": tot_cp_w, "fcr": tot_cp_w / tot_cp_c if tot_cp_c else 0.0},
        "ProofSci4D_V2_on_PointNet": {
            "certified": tot_v2_c,
            "wrong": tot_v2_w,
            "fcr": tot_v2_w / tot_v2_c if tot_v2_c else 0.0,
            "mcnemar_p_vs_mc": _two_sided_mcnemar(all_mc_err, all_v2_err),
        },
    }

    out_path = res_dir / "tf3_pointnet_conformal_n521.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PointNet / MC-Dropout / HeteroNLL / Conformal complete!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
