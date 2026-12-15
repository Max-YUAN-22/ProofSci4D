"""One-command reproducible evaluation harness for SciAgentDSL v2 (RQ1-RQ4 + Figures)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict

from sci_agent_dsl.benchmarks.baselines import build_iterative_campaign, run_baseline_suite
from sci_agent_dsl.benchmarks.fault_suite import generate_fault_benchmark_suite
from sci_agent_dsl.benchmarks.wide_dag_bench import run_wide_dag_benchmark
from sci_agent_dsl.tools.real_science import HAS_RDKIT, HAS_TRIMESH, build_real_scientific_tools
from sci_agent_dsl.verifier import StaticVerifier


def evaluate_rq1_fault_interception() -> Dict[str, Any]:
    cases = generate_fault_benchmark_suite(seed=42)
    verifier = StaticVerifier()

    tp = fp = tn = fn = 0
    per_category: Dict[str, Dict[str, int]] = {}
    t0 = time.perf_counter()

    for case in cases:
        rep = verifier.verify(case.workflow)
        predicted_fault = not rep.is_valid
        if case.is_faulty:
            bucket = per_category.setdefault(case.expected_category, {"total": 0, "detected": 0, "exact_cat": 0})
            bucket["total"] += 1
            if predicted_fault:
                tp += 1
                bucket["detected"] += 1
                if case.expected_category in rep.error_categories:
                    bucket["exact_cat"] += 1
            else:
                fn += 1
        else:
            if predicted_fault:
                fp += 1
            else:
                tn += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "total_cases": len(cases),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "avg_verify_ms_per_workflow": round(elapsed_ms / len(cases), 4),
        "per_category": per_category,
        "rdkit_enabled": HAS_RDKIT,
        "trimesh_enabled": HAS_TRIMESH,
    }


def main() -> None:
    rq1 = evaluate_rq1_fault_interception()
    campaign = build_iterative_campaign(num_aidd=15, num_dental=15, seed=42)

    use_real = HAS_RDKIT and HAS_TRIMESH
    real_tools = build_real_scientific_tools() if use_real else None
    rq2_rq3 = run_baseline_suite(campaign, tools_override=real_tools)
    rq3_wide = run_wide_dag_benchmark(trials=5, scale_sleep=0.015)

    out = {
        "backend": {"rdkit": HAS_RDKIT, "trimesh": HAS_TRIMESH, "mode": "real_science" if use_real else "fallback"},
        "rq1_fault_interception": rq1,
        "rq2_rq3_real_science_campaign": rq2_rq3,
        "rq3_wide_dag_atslp": rq3_wide,
    }
    out_dir = Path(__file__).resolve().parents[2] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "eval_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Generate vector PDF + 300 DPI PNG figures if matplotlib is installed
    figures_generated = False
    try:
        from sci_agent_dsl.benchmarks.make_figures import generate_all_figures
        generate_all_figures(out_path, out_dir / "figures")
        figures_generated = True
    except Exception as exc:
        print(f"[Note] Skipped figure generation: {exc}")

    print(f"=== Backend: RDKit={HAS_RDKIT}, Trimesh={HAS_TRIMESH} ===")
    print("\n=== RQ1: 240-Case Scientific Workflow Static Fault Interception ===")
    print(
        f"Total={rq1['total_cases']} | TP={rq1['tp']} FP={rq1['fp']} TN={rq1['tn']} FN={rq1['fn']} | "
        f"Precision={rq1['precision']:.4f} Recall={rq1['recall']:.4f} F1={rq1['f1']:.4f} | "
        f"Avg Verify={rq1['avg_verify_ms_per_workflow']:.3f} ms/workflow"
    )
    for cat, stats in rq1["per_category"].items():
        print(f"  - {cat:32s}: detected={stats['detected']}/{stats['total']}, exact_cat={stats['exact_cat']}/{stats['total']}")

    print("\n=== RQ2: 30-Workflow Real RDKit + Trimesh Iterative Campaign ===")
    header = f"{'Method':22s} | {'Valid':>5s} | {'Blocked':>7s} | {'Leaks':>5s} | {'Wall(ms)':>8s} | {'Cost($)':>7s} | {'Tokens':>7s} | {'Tools':>5s} | {'HitRate':>7s}"
    print(header)
    print("-" * len(header))
    for method, m in rq2_rq3.items():
        print(
            f"{method:22s} | {m['completed_valid']:5d} | {m['rejected_statically']:7d} | "
            f"{m['silent_fault_leaks']:5d} | {m['total_wall_ms']:8.2f} | "
            f"{m['total_cost_usd']:7.4f} | {m['total_tokens']:7d} | {m['tool_calls_executed']:5d} | {m['cache_hit_rate']:7.2%}"
        )

    print("\n=== RQ3: Wide Heterogeneous DAG ATSLP vs FIFO Scheduling (5 trials) ===")
    for k, v in rq3_wide.items():
        print(
            f"  - {k:10s}: FIFO={v['fifo_mean_ms']:.2f} ms | ATSLP={v['atslp_mean_ms']:.2f} ms | "
            f"Makespan Reduction={v['makespan_reduction_pct']:.2f}%"
        )

    print(f"\nSaved JSON summary: {out_path}")
    if figures_generated:
        print(f"Saved publication figures: {out_dir / 'figures'}")


if __name__ == "__main__":
    main()
