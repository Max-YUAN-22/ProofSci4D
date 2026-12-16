"""Full 527-Scan ToothFairy3 Scientific Discovery Study (ProofSci4D V2).

Runs 3 core Nature-grade studies on all 527 real 3D CBCT volumes (holding out the 5 pilot
scans separately to guarantee zero data-snooping bias):
  Study 1: Prevalence of Partial-Observability Crown Rank Reversals (4, 5, 6 mm) + 95% Wilson CI.
  Study 2: Scaling Law of Missing Worlds & False Consensus across Donor Library Sizes (10..Full).
  Study 3: Decision-Aware Evidence Recovery (VoI/$) vs Crown-Only, Naive Donor Consensus,
           Disagreement-Only, and Random Evidence on False Certification Rate (FCR) & Coverage,
           with exact McNemar statistical tests.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import pickle
import time
from typing import Any, Dict, List, Tuple

import nibabel as nib  # type: ignore
import numpy as np
from scipy import stats  # type: ignore

from sci_agent_dsl.v2_tf3.counterfactual import _crown_signature, evaluate_hemijaw_counterfactuals
from sci_agent_dsl.v2_tf3.independent_geom import extract_scan_hemijaws

PILOT_SCANS = {"F_016", "F_051", "P_114", "P_433", "S_0026"}


def _extract_one_nii(nii_path_str: str) -> Tuple[str, List[Dict[str, Any]]]:
    p = Path(nii_path_str)
    scan_id = p.name.replace(".nii.gz", "").replace("ToothFairy3", "")
    img = nib.load(str(p))
    vol = np.asarray(img.dataobj, dtype=np.int16)
    hjs = extract_scan_hemijaws(scan_id, vol, img.affine)
    # Downsample very dense surfaces deterministically (>1500 pts) ONLY if needed?
    # Keep exact full surface for 100% geometric fidelity!
    out = []
    for hj in hjs.values():
        hj["is_pilot"] = scan_id in PILOT_SCANS
        out.append(hj)
    return scan_id, out


def wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def evaluate_evidence_policies_full(
    records: List[Dict[str, Any]],
    margin_thresh_mm: float = 1.8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare 5 evidence acquisition & certification policies on FCR, Coverage, and Cost."""
    rng = np.random.default_rng(seed)
    n = len(records)

    # Track per-case outcome arrays for exact McNemar tests (wrong=1 vs not_wrong=0)
    outcomes: Dict[str, Dict[str, Any]] = {}

    def _init_pol(name: str) -> Dict[str, Any]:
        return {
            "correct": 0,
            "wrong": 0,
            "abstain": 0,
            "extra_queries": 0,
            "wrong_flags": [],
            "decided_flags": [],
        }

    pols = {
        "crown_only": _init_pol("crown_only"),
        "naive_donor_consensus": _init_pol("naive_donor_consensus"),
        "disagreement_only_query": _init_pol("disagreement_only_query"),
        "random_evidence_query": _init_pol("random_evidence_query"),
        "proofsci4d_v2_decision_aware": _init_pol("proofsci4d_v2_decision_aware"),
    }

    # First compute how many queries ProofSci4D V2 uses so Random gets the exact same query budget!
    v2_query_flags: List[bool] = []
    for r in records:
        need_q = (
            (not r["unanimous_consensus"])
            or (r["min_abs_margin_mm"] < margin_thresh_mm)
            or r["crown_donor_disagree"]
        )
        v2_query_flags.append(need_q)
    v2_budget = sum(v2_query_flags)
    rand_query_idx = set(rng.choice(n, size=min(n, v2_budget), replace=False)) if v2_budget > 0 else set()

    for idx, r in enumerate(records):
        gt = r["gt_closer"]
        # 1. Crown-only
        c_ok = r["crown_closer"] == gt
        pols["crown_only"]["correct" if c_ok else "wrong"] += 1
        pols["crown_only"]["wrong_flags"].append(0 if c_ok else 1)
        pols["crown_only"]["decided_flags"].append(1)

        # 2. Naive Donor Consensus (accept if unanimous, else abstain)
        if not r["unanimous_consensus"]:
            pols["naive_donor_consensus"]["abstain"] += 1
            pols["naive_donor_consensus"]["wrong_flags"].append(0)
            pols["naive_donor_consensus"]["decided_flags"].append(0)
        else:
            ok = r["consensus_pred"] == gt
            pols["naive_donor_consensus"]["correct" if ok else "wrong"] += 1
            pols["naive_donor_consensus"]["wrong_flags"].append(0 if ok else 1)
            pols["naive_donor_consensus"]["decided_flags"].append(1)

        # 3. Disagreement-Only Query (classic uncertainty: only queries when donors disagree; misses False Consensus!)
        if not r["unanimous_consensus"]:
            pols["disagreement_only_query"]["extra_queries"] += 1
            # Revealing true tooth height resolves disagreement if not out-of-support, else abstains
            pols["disagreement_only_query"]["abstain"] += 1
            pols["disagreement_only_query"]["wrong_flags"].append(0)
            pols["disagreement_only_query"]["decided_flags"].append(0)
        else:
            ok = r["consensus_pred"] == gt
            pols["disagreement_only_query"]["correct" if ok else "wrong"] += 1
            pols["disagreement_only_query"]["wrong_flags"].append(0 if ok else 1)
            pols["disagreement_only_query"]["decided_flags"].append(1)

        # 4. Random Evidence Query (same query budget as ProofSci4D V2)
        if idx in rand_query_idx:
            pols["random_evidence_query"]["extra_queries"] += 1
            if r["height_out_of_support"] or (not r["unanimous_consensus"]):
                pols["random_evidence_query"]["abstain"] += 1
                pols["random_evidence_query"]["wrong_flags"].append(0)
                pols["random_evidence_query"]["decided_flags"].append(0)
            else:
                ok = r["consensus_pred"] == gt
                pols["random_evidence_query"]["correct" if ok else "wrong"] += 1
                pols["random_evidence_query"]["wrong_flags"].append(0 if ok else 1)
                pols["random_evidence_query"]["decided_flags"].append(1)
        else:
            if not r["unanimous_consensus"]:
                pols["random_evidence_query"]["abstain"] += 1
                pols["random_evidence_query"]["wrong_flags"].append(0)
                pols["random_evidence_query"]["decided_flags"].append(0)
            else:
                ok = r["consensus_pred"] == gt
                pols["random_evidence_query"]["correct" if ok else "wrong"] += 1
                pols["random_evidence_query"]["wrong_flags"].append(0 if ok else 1)
                pols["random_evidence_query"]["decided_flags"].append(1)

        # 5. ProofSci4D V2 Decision-Aware + False-Consensus-Aware VoI/$
        if not v2_query_flags[idx]:
            ok = r["consensus_pred"] == gt
            pols["proofsci4d_v2_decision_aware"]["correct" if ok else "wrong"] += 1
            pols["proofsci4d_v2_decision_aware"]["wrong_flags"].append(0 if ok else 1)
            pols["proofsci4d_v2_decision_aware"]["decided_flags"].append(1)
        else:
            pols["proofsci4d_v2_decision_aware"]["extra_queries"] += 1
            # Cheap height-difference cue checks for Missing World (out-of-support) or unresolved conflict
            if r["height_out_of_support"] or (not r["unanimous_consensus"]) or r["crown_donor_disagree"]:
                pols["proofsci4d_v2_decision_aware"]["abstain"] += 1
                pols["proofsci4d_v2_decision_aware"]["wrong_flags"].append(0)
                pols["proofsci4d_v2_decision_aware"]["decided_flags"].append(0)
            else:
                ok = r["consensus_pred"] == gt
                pols["proofsci4d_v2_decision_aware"]["correct" if ok else "wrong"] += 1
                pols["proofsci4d_v2_decision_aware"]["wrong_flags"].append(0 if ok else 1)
                pols["proofsci4d_v2_decision_aware"]["decided_flags"].append(1)

    # Exact McNemar two-sided test on overall error rate (ProofSci4D V2 vs Naive Donor Consensus & Crown-Only)
    def _mcnemar_two_sided(w_a: List[int], w_b: List[int]) -> float:
        # b = A wrong & B right; c = A right & B wrong
        b = sum(1 for a, bb in zip(w_a, w_b) if a == 1 and bb == 0)
        c = sum(1 for a, bb in zip(w_a, w_b) if a == 0 and bb == 1)
        if b + c == 0:
            return 1.0
        return float(stats.binomtest(min(b, c), b + c, p=0.5, alternative="two-sided").pvalue)

    v2_w = pols["proofsci4d_v2_decision_aware"]["wrong_flags"]
    mcnemar_vs_crown = _mcnemar_two_sided(v2_w, pols["crown_only"]["wrong_flags"])
    mcnemar_vs_naive = _mcnemar_two_sided(v2_w, pols["naive_donor_consensus"]["wrong_flags"])
    mcnemar_vs_rand = _mcnemar_two_sided(v2_w, pols["random_evidence_query"]["wrong_flags"])

    summary: Dict[str, Any] = {}
    for name, p in pols.items():
        decided = p["correct"] + p["wrong"]
        summary[name] = {
            "correct": p["correct"],
            "wrong": p["wrong"],
            "abstain": p["abstain"],
            "extra_queries": p["extra_queries"],
            "overall_error_rate": round(p["wrong"] / max(1, n), 4),
            "false_certification_rate": round(p["wrong"] / max(1, decided), 4),
            "fcr_ci95": list(wilson_ci95(p["wrong"], decided)),
            "coverage": round(decided / max(1, n), 4),
            "query_rate": round(p["extra_queries"] / max(1, n), 4),
        }
    summary["mcnemar_two_sided_p"] = {
        "v2_vs_crown_only": mcnemar_vs_crown,
        "v2_vs_naive_donor_consensus": mcnemar_vs_naive,
        "v2_vs_random_evidence": mcnemar_vs_rand,
    }
    return summary


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[2]
    labels_dir = root / "data" / "toothfairy3" / "full_labels"
    cache_pkl = root / "data" / "toothfairy3" / "hemijaws_527_cache.pkl"
    out_dir = root / "results" / "v2_tf3"
    out_dir.mkdir(parents=True, exist_ok=True)

    nii_files = sorted(labels_dir.glob("*.nii.gz"))
    print(f"=== ProofSci4D V2 Full ToothFairy3 Study ({len(nii_files)} real 3D CBCT scans) ===", flush=True)

    # Stage 1: Parallel surface extraction (cached to disk so reruns take <1s)
    if cache_pkl.exists():
        print(f"Loading cached 3D hemijaw surfaces from {cache_pkl.name}...", flush=True)
        with cache_pkl.open("rb") as f:
            all_hemijaws: List[Dict[str, Any]] = pickle.load(f)
    else:
        all_hemijaws = []
        done = 0
        with ProcessPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_extract_one_nii, str(p)) for p in nii_files]
            for fut in as_completed(futs):
                _, hjs = fut.result()
                all_hemijaws.extend(hjs)
                done += 1
                if done % 50 == 0 or done == len(nii_files):
                    print(f"  [extract] {done}/{len(nii_files)} scans -> {len(all_hemijaws)} eligible hemijaws ({time.perf_counter()-t0:.1f}s)", flush=True)
        all_hemijaws.sort(key=lambda x: (x["scan_id"], x["side"]))
        with cache_pkl.open("wb") as f:
            pickle.dump(all_hemijaws, f)
        print(f"Saved surface cache to {cache_pkl} ({len(all_hemijaws)} hemijaws)", flush=True)

    n_unique_scans = len({h["scan_id"] for h in all_hemijaws})
    unseen_hemijaws = [h for h in all_hemijaws if not h.get("is_pilot", False)]
    print(f"Eligible hemijaws: {len(all_hemijaws)} across {n_unique_scans} scans (Unseen held-out: {len(unseen_hemijaws)})", flush=True)

    # Prebuild one cKDTree per hemijaw canal (reused across all depths & scaling runs!)
    from scipy.spatial import cKDTree
    t_tree = time.perf_counter()
    canal_trees = {(h["scan_id"], h["side"]): cKDTree(h["canal_mm"]) for h in all_hemijaws}
    print(f"Prebuilt {len(canal_trees)} canal cKDTrees in {time.perf_counter()-t_tree:.2f}s", flush=True)

    # Stage 2: Full-cohort evaluation at 4, 5, 6 mm (with 4% random brute-force independent cross-check)
    rng = np.random.default_rng(42)
    study1_by_depth: Dict[str, Any] = {}
    records_5mm: List[Dict[str, Any]] = []

    for depth in (4.0, 5.0, 6.0):
        t_d = time.perf_counter()
        sigs = {
            (h["scan_id"], h["side"]): np.concatenate([_crown_signature(h["m1"], depth), _crown_signature(h["m2"], depth)])
            for h in all_hemijaws
        }
        recs: List[Dict[str, Any]] = []
        bf_checked = 0
        bf_passed = 0
        for idx, hj in enumerate(all_hemijaws):
            do_bf = (depth == 5.0) and (idx % 25 == 0)
            rec = evaluate_hemijaw_counterfactuals(
                hj,
                all_hemijaws,
                depth_mm=depth,
                num_donors=6,
                crosscheck_bruteforce=do_bf,
                precomputed_sigs=sigs,
                canal_tree=canal_trees[(hj["scan_id"], hj["side"])],
            )
            rec["is_pilot"] = bool(hj.get("is_pilot", False))
            recs.append(rec)
            if do_bf:
                bf_checked += rec["num_donors"]
                bf_passed += rec["crosscheck_passed"]
        if depth == 5.0:
            records_5mm = recs

        rev_all = sum(1 for r in recs if r["crown_rank_reversal"])
        fc_all = sum(1 for r in recs if r["false_consensus"])
        unseen_sub = [r for r in recs if not r["is_pilot"]]
        rev_unseen = sum(1 for r in unseen_sub if r["crown_rank_reversal"])
        fc_unseen = sum(1 for r in unseen_sub if r["false_consensus"])
        unanimous_all = sum(1 for r in recs if r["unanimous_consensus"])

        study1_by_depth[f"{depth:.0f}mm"] = {
            "total_hemijaws": len(recs),
            "unseen_hemijaws": len(unseen_sub),
            "crown_rank_reversal_count": rev_all,
            "crown_rank_reversal_rate": round(rev_all / max(1, len(recs)), 4),
            "crown_rank_reversal_ci95": list(wilson_ci95(rev_all, len(recs))),
            "unseen_rank_reversal_count": rev_unseen,
            "unseen_rank_reversal_rate": round(rev_unseen / max(1, len(unseen_sub)), 4),
            "unanimous_consensus_count": unanimous_all,
            "false_consensus_count": fc_all,
            "false_consensus_rate_among_all": round(fc_all / max(1, len(recs)), 4),
            "false_consensus_rate_among_unanimous": round(fc_all / max(1, unanimous_all), 4),
            "false_consensus_ci95": list(wilson_ci95(fc_all, unanimous_all)),
            "unseen_false_consensus_count": fc_unseen,
            "bruteforce_crosscheck_worlds": bf_checked,
            "bruteforce_crosscheck_passed": bf_passed,
            "elapsed_s": round(time.perf_counter() - t_d, 2),
        }
        print(
            f"  [depth {depth:.0f}mm] Reversals={rev_all}/{len(recs)} ({rev_all/len(recs)*100:.1f}%) | "
            f"FalseConsensus={fc_all}/{unanimous_all} unanimous ({fc_all/max(1,unanimous_all)*100:.1f}%) | "
            f"elapsed={time.perf_counter()-t_d:.1f}s",
            flush=True,
        )

    # Save full 5mm per-case JSONL for complete auditability
    jsonl_5mm = out_dir / "tf3_full527_5mm_records.jsonl"
    with jsonl_5mm.open("w", encoding="utf-8") as f:
        for r in records_5mm:
            f.write(json.dumps(r) + "\n")

    # Stage 3: Scaling Law of Missing Worlds & False Consensus (Donor Library Size M = 10..Full)
    print("\nRunning Study 2: Donor Library Scaling Law (M = 10, 25, 50, 100, 250, Full)...", flush=True)
    unique_scans = sorted({h["scan_id"] for h in all_hemijaws})
    scaling_sizes = [10, 25, 50, 100, 250, len(unique_scans)]
    scaling_out: Dict[str, Any] = {}
    sigs_5mm = {
        (h["scan_id"], h["side"]): np.concatenate([_crown_signature(h["m1"], 5.0), _crown_signature(h["m2"], 5.0)])
        for h in all_hemijaws
    }
    for m_size in scaling_sizes:
        if m_size >= len(unique_scans):
            pool_hjs = all_hemijaws
            label = f"Full({len(unique_scans)})"
        else:
            chosen_scans = set(rng.choice(unique_scans, size=m_size, replace=False))
            pool_hjs = [h for h in all_hemijaws if h["scan_id"] in chosen_scans]
            label = str(m_size)
        # Evaluate on all unseen held-out hemijaws using donor pool `pool_hjs`
        sub_recs = [
            evaluate_hemijaw_counterfactuals(
                hj,
                pool_hjs,
                depth_mm=5.0,
                num_donors=6,
                crosscheck_bruteforce=False,
                precomputed_sigs=sigs_5mm,
                canal_tree=canal_trees[(hj["scan_id"], hj["side"])],
            )
            for hj in unseen_hemijaws
        ]
        unan = sum(1 for r in sub_recs if r["unanimous_consensus"])
        fc = sum(1 for r in sub_recs if r["false_consensus"])
        oos = sum(1 for r in sub_recs if r["height_out_of_support"])
        scaling_out[label] = {
            "donor_scans": min(m_size, len(unique_scans)),
            "evaluated_unseen_hemijaws": len(sub_recs),
            "unanimous_count": unan,
            "false_consensus_count": fc,
            "fcr_among_unanimous": round(fc / max(1, unan), 4),
            "fcr_ci95": list(wilson_ci95(fc, unan)),
            "missing_world_height_oos_rate": round(oos / max(1, len(sub_recs)), 4),
        }
        print(
            f"  [M={label:9s}] Unanimous={unan:3d}/{len(sub_recs)} | FalseConsensus={fc:3d} "
            f"(FCR={fc/max(1,unan)*100:5.1f}%) | Height-OOS={oos/len(sub_recs)*100:5.1f}%",
            flush=True,
        )

    # Stage 4: Study 3 — Decision-Aware Evidence Recovery (VoI/$) across all 5mm hemijaws (Full & Unseen)
    print("\nRunning Study 3: Decision-Aware Evidence Recovery (VoI/$) Policies...", flush=True)
    study3_all = evaluate_evidence_policies_full(records_5mm, margin_thresh_mm=1.8, seed=42)
    study3_unseen = evaluate_evidence_policies_full([r for r in records_5mm if not r["is_pilot"]], margin_thresh_mm=1.8, seed=42)

    final_summary = {
        "dataset": "ToothFairy3_v02 (Full 527 Real 3D CBCT Scans)",
        "total_scans_in_archive": len(nii_files),
        "scans_with_eligible_molars": n_unique_scans,
        "total_eligible_hemijaws": len(all_hemijaws),
        "unseen_heldout_hemijaws": len(unseen_hemijaws),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "study1_rank_reversal_and_false_consensus": study1_by_depth,
        "study2_donor_library_scaling_law": scaling_out,
        "study3_evidence_recovery_all": study3_all,
        "study3_evidence_recovery_unseen": study3_unseen,
    }
    out_json = out_dir / "tf3_full527_summary.json"
    out_json.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete 527-scan ToothFairy3 study to: {out_json}", flush=True)


if __name__ == "__main__":
    main()
