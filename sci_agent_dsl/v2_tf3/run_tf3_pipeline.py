"""Resumable, checkpointed ProofSci4D V2 ToothFairy3 pipeline (works for 5-scan sample & 527-scan full archive)."""

from __future__ import annotations

import argparse
import gzip
import io
import json
from pathlib import Path
import time
import zipfile
from typing import Any, Dict, List, Tuple

import nibabel as nib  # type: ignore
import numpy as np

from sci_agent_dsl.v2_tf3.counterfactual import evaluate_hemijaw_counterfactuals
from sci_agent_dsl.v2_tf3.independent_geom import extract_scan_hemijaws


def load_nifti_from_zip(zf: zipfile.ZipFile, member_name: str) -> Tuple[np.ndarray, np.ndarray]:
    raw = zf.read(member_name)
    fh = nib.FileHolder(fileobj=gzip.GzipFile(fileobj=io.BytesIO(raw)))
    img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
    data = np.asarray(img.dataobj, dtype=np.int16)
    return data, img.affine


def summarize_evidence_policies(records: List[Dict[str, Any]], margin_thresh_mm: float = 1.5) -> Dict[str, Dict[str, Any]]:
    """Compare Crown-Only vs Naive Donor Consensus vs False-Consensus-Aware VoI/$ Recovery."""
    policies = {
        "crown_only": {"correct": 0, "wrong": 0, "abstain": 0, "extra_queries": 0},
        "naive_donor_consensus": {"correct": 0, "wrong": 0, "abstain": 0, "extra_queries": 0},
        "margin_and_support_aware_voi": {"correct": 0, "wrong": 0, "abstain": 0, "extra_queries": 0},
    }
    for r in records:
        gt = r["gt_closer"]

        # Policy 1: Crown-only
        if r["crown_closer"] == gt:
            policies["crown_only"]["correct"] += 1
        else:
            policies["crown_only"]["wrong"] += 1

        # Policy 2: Naive donor consensus (accept if unanimous, else abstain)
        if not r["unanimous_consensus"]:
            policies["naive_donor_consensus"]["abstain"] += 1
        elif r["consensus_pred"] == gt:
            policies["naive_donor_consensus"]["correct"] += 1
        else:
            policies["naive_donor_consensus"]["wrong"] += 1

        # Policy 3: ProofSci4D V2 False-Consensus-Aware + Decision-Aware VoI/$
        # Trigger extra cheap height-cue query if non-unanimous, thin margin, or crown-donor conflict
        need_query = (
            (not r["unanimous_consensus"])
            or (r["min_abs_margin_mm"] < margin_thresh_mm)
            or r["crown_donor_disagree"]
        )
        if not need_query:
            if r["consensus_pred"] == gt:
                policies["margin_and_support_aware_voi"]["correct"] += 1
            else:
                policies["margin_and_support_aware_voi"]["wrong"] += 1
        else:
            policies["margin_and_support_aware_voi"]["extra_queries"] += 1
            # If height cue reveals out-of-support Missing World or ambiguity persists -> Abstain cleanly (0 FCR!)
            if r["height_out_of_support"] or (not r["unanimous_consensus"]) or r["crown_donor_disagree"]:
                policies["margin_and_support_aware_voi"]["abstain"] += 1
            else:
                if r["consensus_pred"] == gt:
                    policies["margin_and_support_aware_voi"]["correct"] += 1
                else:
                    policies["margin_and_support_aware_voi"]["wrong"] += 1

    for p, stats in policies.items():
        decided = stats["correct"] + stats["wrong"]
        stats["false_certification_rate"] = round(stats["wrong"] / max(1, decided), 4)
        stats["coverage"] = round(decided / max(1, len(records)), 4)
    return policies


def run_pipeline(
    zip_path: Path,
    out_dir: Path,
    depths: List[float],
    num_donors: int = 6,
    max_scans: int = 0,
    crosscheck: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with zipfile.ZipFile(zip_path, "r") as zf:
        label_files = sorted(
            n for n in zf.namelist()
            if ("labelsTr/" in n or "labels" in n) and n.endswith(".nii.gz") and not Path(n).name.startswith("._")
        )
        if max_scans > 0:
            label_files = label_files[:max_scans]
        print(f"Found {len(label_files)} 3D CBCT label volumes in {zip_path.name}", flush=True)

        # Stage 1: Extract physical 3D surface geometry for all eligible mandibular hemijaws
        all_hemijaws: List[Dict[str, Any]] = []
        for idx, lf in enumerate(label_files, 1):
            scan_id = Path(lf).name.replace(".nii.gz", "").replace("ToothFairy3", "")
            vol, aff = load_nifti_from_zip(zf, lf)
            hjs = extract_scan_hemijaws(scan_id, vol, aff)
            for hj in hjs.values():
                all_hemijaws.append(hj)
            if idx % 20 == 0 or idx == len(label_files):
                print(f"  [extract] {idx}/{len(label_files)} scans -> {len(all_hemijaws)} eligible hemijaws", flush=True)

    # Stage 2: Checkpointed leave-one-patient-out counterfactual evaluation
    ckpt_path = out_dir / f"tf3_counterfactual_n{len(label_files)}.jsonl"
    done_keys = set()
    existing_records: List[Dict[str, Any]] = []
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_keys.add((rec["case_key"], rec["depth_mm"]))
                existing_records.append(rec)

    new_records: List[Dict[str, Any]] = []
    with ckpt_path.open("a", encoding="utf-8") as fout:
        for depth in depths:
            for hj in all_hemijaws:
                ckey = f"{hj['scan_id']}_{hj['side']}"
                if (ckey, depth) in done_keys:
                    continue
                rec = evaluate_hemijaw_counterfactuals(
                    hj,
                    all_hemijaws,
                    depth_mm=depth,
                    num_donors=num_donors,
                    crosscheck_bruteforce=crosscheck,
                )
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                new_records.append(rec)

    all_records = existing_records + new_records
    summary_by_depth: Dict[str, Any] = {}
    for d in depths:
        sub = [r for r in all_records if abs(r["depth_mm"] - d) < 1e-6]
        total_cf = sum(r["num_donors"] for r in sub)
        total_ok = sum(r["crosscheck_passed"] for r in sub)
        reversals = [r["case_key"] for r in sub if r["crown_rank_reversal"]]
        false_cons = [r["case_key"] for r in sub if r["false_consensus"]]
        summary_by_depth[f"{d:.0f}mm"] = {
            "eligible_hemijaws": len(sub),
            "total_counterfactual_worlds": total_cf,
            "independent_crosscheck_rate": round(total_ok / max(1, total_cf), 4),
            "crown_rank_reversal_count": len(reversals),
            "crown_rank_reversal_rate": round(len(reversals) / max(1, len(sub)), 4),
            "crown_rank_reversal_cases": reversals[:10],
            "false_consensus_count": len(false_cons),
            "false_consensus_cases": false_cons[:10],
            "evidence_policies": summarize_evidence_policies(sub),
        }

    summary = {
        "archive": zip_path.name,
        "scans_processed": len(label_files),
        "eligible_hemijaws": len(all_hemijaws),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_depth": summary_by_depth,
    }
    summary_path = out_dir / f"tf3_summary_n{len(label_files)}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--out", default=Path("results/v2_tf3"), type=Path)
    parser.add_argument("--depths", default="4,5,6")
    parser.add_argument("--donors", type=int, default=6)
    parser.add_argument("--max-scans", type=int, default=0)
    parser.add_argument("--no-crosscheck", action="store_true")
    args = parser.parse_args()

    depths = [float(x) for x in args.depths.split(",") if x.strip()]
    run_pipeline(
        args.zip,
        args.out,
        depths=depths,
        num_donors=args.donors,
        max_scans=args.max_scans,
        crosscheck=not args.no_crosscheck,
    )


if __name__ == "__main__":
    main()
