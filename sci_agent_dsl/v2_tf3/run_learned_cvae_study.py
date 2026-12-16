"""Study 6: Does False Consensus Persist in Learned Conditional 3D Generative Models?

Trains a 5-fold patient-grouped Conditional Bayesian PCA-Gaussian 3D Root Shape Generator
p_theta(X_root^{M1}, X_root^{M2} | Y_crown) on the 527 ToothFairy3 CBCT cohort (evaluated on
all 521 strictly unseen hemijaws, zero same-patient leakage).

Tests:
1. Naive posterior consensus across K in {6, 12, 24} sampled counterfactual 3D worlds.
2. Whether increasing sample size K eliminates False Consensus or leaves residual tail failure.
3. ProofSci4D V2 Posterior Margin + Support Guard (Mahalanobis crown OOD + decision margin)
   and Decision-Aware VoI acquisition on the learned generative model.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any, Dict, List

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import binomtest

from sci_agent_dsl.v2_tf3.counterfactual import _crown_signature
from sci_agent_dsl.v2_tf3.independent_geom import truncate_crown_mm
from sci_agent_dsl.v2_tf3.recon_vs_decision_bench import _canonical_root_relative

PILOT_SCANS = {"F_016", "F_051", "P_114", "P_433", "S_0026"}


def _two_sided_mcnemar(err_a: List[bool], err_b: List[bool]) -> Dict[str, Any]:
    n01 = sum((not a) and b for a, b in zip(err_a, err_b))
    n10 = sum(a and (not b) for a, b in zip(err_a, err_b))
    p = float(binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue) if (n01 + n10) > 0 else 1.0
    return {"n01": n01, "n10": n10, "p_two_sided": p}


def main() -> None:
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

    # Precompute canonical 256-pt relative roots & crown features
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
    )  # (N, 1536)
    X_crown = np.stack(
        [np.concatenate([_crown_signature(h["m1"], 5.0), _crown_signature(h["m2"], 5.0)]) for h in all_hjs],
        axis=0,
    )  # (N, 6)

    # Prebuild canal KD-trees for fast exact Euclidean distance
    canal_trees = {(h["scan_id"], h["side"]): cKDTree(h["canal_mm"]) for h in all_hjs}

    # 5-fold patient-grouped CV
    unique_scans = sorted({h["scan_id"] for h in all_hjs})
    scan_to_fold = {sid: i % 5 for i, sid in enumerate(unique_scans)}

    n_latent = 16
    K_max = 24
    rng = np.random.default_rng(2026)

    # Store per-hemijaw posterior samples' deltas (d_m1 - d_m2) and Mahalanobis crown distance
    per_case: List[Dict[str, Any]] = []
    pca_var_explained: List[float] = []

    for fold in range(5):
        te_idx = [i for i, h in enumerate(all_hjs) if scan_to_fold[h["scan_id"]] == fold]
        tr_idx = [i for i, h in enumerate(all_hjs) if scan_to_fold[h["scan_id"]] != fold]

        Y_tr = Y_joint[tr_idx]
        X_tr = X_crown[tr_idx]

        # 1. Fit PCA latent basis on training roots
        y_mean = Y_tr.mean(axis=0)
        Yc_tr = Y_tr - y_mean
        U, S, Vt = np.linalg.svd(Yc_tr, full_matrices=False)
        basis = Vt[:n_latent]  # (16, 1536)
        var_exp = float(np.sum(S[:n_latent] ** 2) / np.sum(S ** 2))
        pca_var_explained.append(var_exp)
        Z_tr = Yc_tr @ basis.T  # (N_tr, 16)

        # 2. Standardize crown features + fit Mahalanobis distribution for crown support
        x_mu = X_tr.mean(axis=0)
        x_sd = X_tr.std(axis=0) + 1e-6
        Xn_tr = (X_tr - x_mu) / x_sd
        cov_x = np.cov(Xn_tr, rowvar=False) + 1e-3 * np.eye(Xn_tr.shape[1])
        inv_cov_x = np.linalg.inv(cov_x)

        # 3. Fit Bayesian Ridge conditional mean Z | X and residual covariance Sigma_post
        X_aug_tr = np.hstack([Xn_tr, np.ones((len(tr_idx), 1))])
        reg = 10.0 * np.eye(X_aug_tr.shape[1])
        reg[-1, -1] = 0.0
        W = np.linalg.solve(X_aug_tr.T @ X_aug_tr + reg, X_aug_tr.T @ Z_tr)
        resid_tr = Z_tr - X_aug_tr @ W
        Sigma_post = np.cov(resid_tr, rowvar=False) + 1e-4 * np.eye(n_latent)
        L_post = np.linalg.cholesky(Sigma_post)

        # Evaluate on strictly unseen test hemijaws in this fold
        for idx in te_idx:
            h = all_hjs[idx]
            sid, side = h["scan_id"], h["side"]
            if sid in PILOT_SCANS:
                continue
            key = (sid, side)
            rec = rec_map[key]
            true_closer = rec["gt_closer"]
            c_tree = canal_trees[key]

            xn = (X_crown[idx] - x_mu) / x_sd
            maha_crown = float(np.sqrt(xn @ inv_cov_x @ xn))
            x_aug = np.concatenate([xn, [1.0]])
            z_mu = x_aug @ W

            # Precompute exact immutable crown-to-canal distances and crown centroids once per hemijaw
            cr1 = truncate_crown_mm(h["m1"].surface_mm, 5.0)
            cr2 = truncate_crown_mm(h["m2"].surface_mm, 5.0)
            d1_cr = float(np.min(c_tree.query(cr1, k=1)[0]))
            d2_cr = float(np.min(c_tree.query(cr2, k=1)[0]))
            c1_xy = np.mean(cr1[:, :2], axis=0)
            c2_xy = np.mean(cr2[:, :2], axis=0)
            off1 = np.array([c1_xy[0], c1_xy[1], h["m1"].z_top])
            off2 = np.array([c2_xy[0], c2_xy[1], h["m2"].z_top])
            sign_x = -1.0 if side == "R" else 1.0

            def _root_min_dist(rel_pts: np.ndarray, off: np.ndarray, d_cr: float) -> float:
                pts = rel_pts.copy()
                pts[:, 0] *= sign_x
                pts += off
                return min(d_cr, float(np.min(c_tree.query(pts, k=1)[0])))

            # Posterior mean prediction
            y_mu = y_mean + z_mu @ basis
            d1_mu = _root_min_dist(y_mu[: n_pts * 3].reshape(n_pts, 3), off1, d1_cr)
            d2_mu = _root_min_dist(y_mu[n_pts * 3 :].reshape(n_pts, 3), off2, d2_cr)
            delta_mu = d1_mu - d2_mu

            # Sample K_max counterfactual 3D worlds from p_theta(Z | Y_crown) in ONE vectorized batch
            eps = rng.standard_normal((K_max, n_latent))
            Z_samp = z_mu[None, :] + eps @ L_post.T
            Y_samp = y_mean[None, :] + Z_samp @ basis

            r1_batch = Y_samp[:, : n_pts * 3].reshape(K_max, n_pts, 3).copy()
            r2_batch = Y_samp[:, n_pts * 3 :].reshape(K_max, n_pts, 3).copy()
            r1_batch[:, :, 0] *= sign_x
            r2_batch[:, :, 0] *= sign_x
            r1_batch += off1[None, None, :]
            r2_batch += off2[None, None, :]

            d1_all = c_tree.query(r1_batch.reshape(-1, 3), k=1, workers=-1)[0].reshape(K_max, n_pts)
            d2_all = c_tree.query(r2_batch.reshape(-1, 3), k=1, workers=-1)[0].reshape(K_max, n_pts)
            d1_mins = np.minimum(d1_cr, np.min(d1_all, axis=1))
            d2_mins = np.minimum(d2_cr, np.min(d2_all, axis=1))
            deltas_arr = d1_mins - d2_mins
            sample_deltas = [float(x) for x in deltas_arr]
            sample_preds = ["M1" if x < 0 else "M2" for x in sample_deltas]

            per_case.append(
                {
                    "scan_id": sid,
                    "side": side,
                    "true_closer": true_closer,
                    "delta_mu": delta_mu,
                    "maha_crown": maha_crown,
                    "sample_deltas": sample_deltas,
                    "sample_preds": sample_preds,
                }
            )

    n_unseen = len(per_case)
    summary: Dict[str, Any] = {
        "n_unseen_hemijaws": n_unseen,
        "n_latent": n_latent,
        "mean_pca_variance_explained": float(np.mean(pca_var_explained)),
        "posterior_mean_only": {},
        "naive_consensus_by_K": {},
        "proofsci4d_v2_guarded": {},
        "voi_pareto_K12": [],
    }

    # 1. Posterior Mean Point Estimate
    pm_wrong = sum((("M1" if c["delta_mu"] < 0 else "M2") != c["true_closer"]) for c in per_case)
    summary["posterior_mean_only"] = {
        "correct": n_unseen - pm_wrong,
        "wrong": pm_wrong,
        "error_rate": pm_wrong / n_unseen,
        "reliability": 1.0 - pm_wrong / n_unseen,
    }

    # 2. Naive Unanimous Consensus across K = 6, 12, 24
    err_flags_by_k: Dict[int, List[bool]] = {}
    for K in [6, 12, 24]:
        unanimous = 0
        correct = 0
        wrong = 0
        abstain = 0
        errs: List[bool] = []
        for c in per_case:
            preds = c["sample_preds"][:K]
            if len(set(preds)) == 1:
                unanimous += 1
                if preds[0] == c["true_closer"]:
                    correct += 1
                    errs.append(False)
                else:
                    wrong += 1
                    errs.append(True)
            else:
                abstain += 1
                errs.append(False)
        err_flags_by_k[K] = errs
        summary["naive_consensus_by_K"][f"K={K}"] = {
            "unanimous": unanimous,
            "coverage": unanimous / n_unseen,
            "correct": correct,
            "wrong": wrong,
            "abstain": abstain,
            "fcr": wrong / unanimous if unanimous else 0.0,
            "overall_error": wrong / n_unseen,
            "certified_reliability": correct / unanimous if unanimous else 1.0,
        }

    # 3. ProofSci4D V2 Guarded Posterior (K=12 unanimous + min |delta| >= 1.5 mm + crown Mahalanobis <= 3.0)
    maha_thresh = 3.0
    margin_thresh = 1.5
    g_cert = 0
    g_correct = 0
    g_wrong = 0
    g_errs: List[bool] = []
    for c in per_case:
        preds = c["sample_preds"][:12]
        deltas = c["sample_deltas"][:12]
        min_abs_d = float(np.min(np.abs(deltas)))
        if len(set(preds)) == 1 and min_abs_d >= margin_thresh and c["maha_crown"] <= maha_thresh:
            g_cert += 1
            if preds[0] == c["true_closer"]:
                g_correct += 1
                g_errs.append(False)
            else:
                g_wrong += 1
                g_errs.append(True)
        else:
            g_errs.append(False)

    mcnemar_k12 = _two_sided_mcnemar(err_flags_by_k[12], g_errs)
    mcnemar_k6 = _two_sided_mcnemar(err_flags_by_k[6], g_errs)
    summary["proofsci4d_v2_guarded"] = {
        "K": 12,
        "margin_thresh_mm": margin_thresh,
        "maha_thresh": maha_thresh,
        "certified": g_cert,
        "coverage": g_cert / n_unseen,
        "correct": g_correct,
        "wrong": g_wrong,
        "abstain": n_unseen - g_cert,
        "fcr": g_wrong / g_cert if g_cert else 0.0,
        "overall_error": g_wrong / n_unseen,
        "certified_reliability": g_correct / g_cert if g_cert else 1.0,
        "mcnemar_vs_K12_naive": mcnemar_k12,
        "mcnemar_vs_K6_naive": mcnemar_k6,
    }

    # 4. VoI Pareto curve on K=12 unanimous cases (prioritize smallest min |delta| / largest Mahalanobis)
    unan_k12 = [c for c in per_case if len(set(c["sample_preds"][:12])) == 1]
    n_u = len(unan_k12)
    # Risk score: high when min |delta| is small (closest to decision boundary)
    risk_scores = np.array([-float(np.min(np.abs(c["sample_deltas"][:12]))) for c in unan_k12])
    voi_order = np.argsort(-risk_scores)  # highest risk first
    is_wrong_u = np.array([c["sample_preds"][0] != c["true_closer"] for c in unan_k12], dtype=bool)
    rng_rand = np.random.default_rng(42)

    for frac in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        q = int(round(frac * n_u))
        # VoI queries top-q risky unanimous cases (abstains/resolves them with CBCT)
        voi_rem_wrong = int(np.sum(is_wrong_u[voi_order[q:]]))
        # Random average over 200 trials
        rand_wrongs = []
        for _ in range(200):
            perm = rng_rand.permutation(n_u)
            rand_wrongs.append(int(np.sum(is_wrong_u[perm[q:]])))
        summary["voi_pareto_K12"].append(
            {
                "query_fraction": frac,
                "queries": q,
                "voi_remaining_wrong": voi_rem_wrong,
                "voi_overall_error": voi_rem_wrong / n_u,
                "random_overall_error": float(np.mean(rand_wrongs)) / n_u,
            }
        )

    out_path = res_dir / "tf3_learned_cvae_n521.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Study 6 (Learned Conditional 3D Shape Generator) complete!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
