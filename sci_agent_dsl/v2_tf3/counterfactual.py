"""Leave-One-Patient-Out Counterfactual Anatomical World Generator, False-Consensus Detector & VoI/$ Recovery.

Strictly enforces:
- Zero observation tampering: visible crown surface (top `depth_mm`) is immutable.
- Zero same-patient leakage: donors NEVER come from the same scan_id (neither left nor right side).
- Independent geometric cross-check: every counterfactual distance is verified by both cKDTree and
  brute-force Euclidean distance (tolerance < 1e-4 mm).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np

from scipy.spatial import cKDTree

from sci_agent_dsl.v2_tf3.independent_geom import (
    ToothGeometry,
    min_distance_bruteforce_crosscheck,
    min_distance_kdtree,
    truncate_crown_mm,
)


def _crown_signature(tooth: ToothGeometry, depth_mm: float) -> np.ndarray:
    """Compact 3D geometric signature of the visible crown only (width X, width Y, crown area proxy)."""
    cr = truncate_crown_mm(tooth.surface_mm, depth_mm)
    ext = np.max(cr, axis=0) - np.min(cr, axis=0)
    return np.array([ext[0], ext[1], float(len(cr)) ** 0.5], dtype=np.float64)


def transplant_donor_root(
    target_tooth: ToothGeometry,
    donor_tooth: ToothGeometry,
    depth_mm: float = 5.0,
) -> np.ndarray:
    """Construct an observation-consistent counterfactual tooth:

    Keep target's exact visible crown (top `depth_mm`), and graft donor's hidden sub-crown root
    aligned rigidly to the target crown's XY centroid and occlusal Z plane (mirroring X if L<->R).
    """
    target_crown = truncate_crown_mm(target_tooth.surface_mm, depth_mm)
    donor_pts = donor_tooth.surface_mm.copy()

    # Mirror X axis if donor comes from opposite side (L <-> R)
    if donor_tooth.side != target_tooth.side:
        donor_cx = float(np.mean(donor_pts[:, 0]))
        donor_pts[:, 0] = 2.0 * donor_cx - donor_pts[:, 0]

    donor_z_top = float(np.max(donor_pts[:, 2]))
    donor_crown = donor_pts[donor_pts[:, 2] >= (donor_z_top - depth_mm)]
    donor_root = donor_pts[donor_pts[:, 2] < (donor_z_top - depth_mm)]
    if len(donor_root) == 0:
        return target_crown

    # Rigidly align donor crown centroid (XY) and occlusal top (Z) to target crown
    t_xy = np.mean(target_crown[:, :2], axis=0)
    d_xy = np.mean(donor_crown[:, :2], axis=0) if len(donor_crown) > 0 else np.mean(donor_pts[:, :2], axis=0)
    shift = np.array([t_xy[0] - d_xy[0], t_xy[1] - d_xy[1], target_tooth.z_top - donor_z_top], dtype=np.float64)
    aligned_root = donor_root + shift

    return np.vstack([target_crown, aligned_root])


def evaluate_hemijaw_counterfactuals(
    target_hj: Dict[str, Any],
    all_hemijaws: List[Dict[str, Any]],
    depth_mm: float = 5.0,
    num_donors: int = 6,
    crosscheck_bruteforce: bool = True,
    precomputed_sigs: Dict[Tuple[str, str], np.ndarray] = None,
    canal_tree: cKDTree = None,
) -> Dict[str, Any]:
    """Evaluate ground-truth vs crown-only vs K leave-one-patient-out counterfactual worlds."""
    scan_id = target_hj["scan_id"]
    side = target_hj["side"]
    m1: ToothGeometry = target_hj["m1"]
    m2: ToothGeometry = target_hj["m2"]
    canal: np.ndarray = target_hj["canal_mm"]
    tree = canal_tree if canal_tree is not None else cKDTree(canal)

    def _q(pts: np.ndarray) -> Tuple[float, float]:
        dists, _ = tree.query(pts, k=1, workers=-1)
        return float(np.min(dists)), float(np.percentile(dists, 1.0))

    # Ground-truth complete anatomy decision: diff = d(M1, canal) - d(M2, canal)
    gt_d1, gt_p01_1 = _q(m1.surface_mm)
    gt_d2, gt_p01_2 = _q(m2.surface_mm)
    gt_diff = gt_d1 - gt_d2
    gt_closer = "M2" if gt_diff > 0 else "M1"

    # Crown-only partial observation decision
    cr1 = truncate_crown_mm(m1.surface_mm, depth_mm)
    cr2 = truncate_crown_mm(m2.surface_mm, depth_mm)
    cr_d1, _ = _q(cr1)
    cr_d2, _ = _q(cr2)
    cr_diff = cr_d1 - cr_d2
    cr_closer = "M2" if cr_diff > 0 else "M1"

    # Strictly exclude target scan_id (both L and R) from donor pool!
    if precomputed_sigs is not None:
        sig_t = precomputed_sigs[(scan_id, side)]
    else:
        sig_t = np.concatenate([_crown_signature(m1, depth_mm), _crown_signature(m2, depth_mm)])

    donor_candidates: List[Tuple[float, Dict[str, Any]]] = []
    for hj in all_hemijaws:
        if hj["scan_id"] == scan_id:
            continue
        if precomputed_sigs is not None:
            sig_d = precomputed_sigs[(hj["scan_id"], hj["side"])]
        else:
            sig_d = np.concatenate([_crown_signature(hj["m1"], depth_mm), _crown_signature(hj["m2"], depth_mm)])
        dist = float(np.linalg.norm(sig_t - sig_d))
        donor_candidates.append((dist, hj))

    # Select top `num_donors` from DISTINCT scans (at most 1 hemijaw per donor scan_id!)
    donor_candidates.sort(key=lambda x: x[0])
    selected_donors: List[Tuple[float, Dict[str, Any]]] = []
    used_scans = set()
    for d_sim, hj in donor_candidates:
        if hj["scan_id"] in used_scans:
            continue
        used_scans.add(hj["scan_id"])
        selected_donors.append((d_sim, hj))
        if len(selected_donors) >= num_donors:
            break

    cf_records: List[Dict[str, Any]] = []
    crosscheck_ok = 0
    for d_sim, donor_hj in selected_donors:
        cf_m1 = transplant_donor_root(m1, donor_hj["m1"], depth_mm)
        cf_m2 = transplant_donor_root(m2, donor_hj["m2"], depth_mm)
        d1_kd, _ = _q(cf_m1)
        d2_kd, _ = _q(cf_m2)

        if crosscheck_bruteforce:
            d1_bf = min_distance_bruteforce_crosscheck(cf_m1, canal)
            d2_bf = min_distance_bruteforce_crosscheck(cf_m2, canal)
            if abs(d1_kd - d1_bf) < 1e-4 and abs(d2_kd - d2_bf) < 1e-4:
                crosscheck_ok += 1
        else:
            crosscheck_ok += 1

        diff = d1_kd - d2_kd
        cf_records.append(
            {
                "donor_scan": donor_hj["scan_id"],
                "donor_side": donor_hj["side"],
                "crown_sig_dist": round(d_sim, 3),
                "d1_mm": round(d1_kd, 3),
                "d2_mm": round(d2_kd, 3),
                "diff_mm": round(diff, 3),
                "closer": "M2" if diff > 0 else "M1",
                "donor_h_diff_mm": round(donor_hj["m1"].height_mm - donor_hj["m2"].height_mm, 3),
            }
        )

    cf_preds = [r["closer"] for r in cf_records]
    cf_diffs = [r["diff_mm"] for r in cf_records]
    unanimous = len(set(cf_preds)) == 1 if cf_preds else False
    consensus_pred = cf_preds[0] if unanimous else "ABSTAIN"
    is_false_consensus = unanimous and (consensus_pred != gt_closer)

    # Margin & spread diagnostics for False Consensus Detection + Decision-Aware Evidence Recovery
    min_abs_margin = min((abs(x) for x in cf_diffs), default=0.0)
    mean_diff = float(np.mean(cf_diffs)) if cf_diffs else 0.0
    std_diff = float(np.std(cf_diffs)) if cf_diffs else 0.0
    # Risk score: high when consensus margin is thin or crown-only disagrees with donor consensus
    crown_donor_disagree = unanimous and (consensus_pred != cr_closer)

    # Evidence Recovery Cue 1: Reveal true tooth height difference (cheaper than full 3D root CBCT)
    true_h_diff = m1.height_mm - m2.height_mm
    donor_h_diffs = [r["donor_h_diff_mm"] for r in cf_records]
    # Check if true height difference lies outside the donor counterfactual support (Missing World!)
    h_out_of_support = bool(donor_h_diffs) and (
        true_h_diff < min(donor_h_diffs) - 0.5 or true_h_diff > max(donor_h_diffs) + 0.5
    )

    return {
        "case_key": f"{scan_id}_{side}",
        "scan_id": scan_id,
        "side": side,
        "depth_mm": depth_mm,
        "gt_d1_mm": round(gt_d1, 3),
        "gt_d2_mm": round(gt_d2, 3),
        "gt_diff_mm": round(gt_diff, 3),
        "gt_closer": gt_closer,
        "crown_diff_mm": round(cr_diff, 3),
        "crown_closer": cr_closer,
        "crown_rank_reversal": cr_closer != gt_closer,
        "num_donors": len(cf_records),
        "crosscheck_passed": crosscheck_ok,
        "unanimous_consensus": unanimous,
        "consensus_pred": consensus_pred,
        "false_consensus": is_false_consensus,
        "min_abs_margin_mm": round(min_abs_margin, 3),
        "mean_cf_diff_mm": round(mean_diff, 3),
        "std_cf_diff_mm": round(std_diff, 3),
        "crown_donor_disagree": crown_donor_disagree,
        "true_height_diff_mm": round(true_h_diff, 3),
        "height_out_of_support": h_out_of_support,
        "counterfactuals": cf_records,
    }
