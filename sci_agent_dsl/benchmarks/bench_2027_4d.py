"""2027 Frontier Benchmark: Z3 Proof-Carrying 4D CEGSS Repair + Epistemic VoI/$ Runtime."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from sci_agent_dsl.prover.z3_repair import (
    verify_and_repair_4d_aidd,
    verify_and_repair_4d_dental,
)
from sci_agent_dsl.runtime.epistemic import (
    HypothesisCandidate,
    run_epistemic_voi_allocation,
)


def run_cegss_4d_repair_benchmark(num_cases_per_domain: int = 50, seed: int = 42) -> Dict[str, Any]:
    """Benchmark Z3 Proof-Carrying verification & minimal repair on 100 4D-AIDD & 4D-Dental cases."""
    rng = np.random.default_rng(seed)

    aidd_repaired = 0
    aidd_times: List[float] = []
    aidd_examples: List[Dict[str, Any]] = []
    for i in range(num_cases_per_domain):
        cert = verify_and_repair_4d_aidd(
            binder_len=int(rng.choice([25, 85, 220])),
            target_start=int(rng.integers(5, 30)),
            target_end=int(rng.integers(120, 210)),
            chain_lo=17,
            chain_hi=131,
            md_ns=float(rng.choice([2.0, 15.0, 50.0])),
            num_designs=int(rng.integers(2, 12)),
            max_budget_usd=6.0,
        )
        aidd_times.append(cert.solver_time_ms)
        if cert.status in ("PROVED_SAFE", "VIOLATION_REPAIRED"):
            aidd_repaired += 1
        if i < 2:
            aidd_examples.append(cert.to_dict())

    dental_repaired = 0
    dental_times: List[float] = []
    dental_examples: List[Dict[str, Any]] = []
    for i in range(num_cases_per_domain):
        cert = verify_and_repair_4d_dental(
            num_stages=int(rng.integers(4, 12)),
            max_translation_mm=float(rng.uniform(2.5, 6.0)),
            max_rotation_deg=float(rng.uniform(15.0, 35.0)),
            root_cortex_clearance_mm=float(rng.uniform(0.1, 1.2)),
            nerve_canal_clearance_mm=float(rng.uniform(0.8, 3.0)),
        )
        dental_times.append(cert.solver_time_ms)
        if cert.status in ("PROVED_SAFE", "VIOLATION_REPAIRED"):
            dental_repaired += 1
        if i < 2:
            dental_examples.append(cert.to_dict())

    return {
        "4d_aidd": {
            "cases": num_cases_per_domain,
            "proved_or_repaired_rate": round(aidd_repaired / num_cases_per_domain, 4),
            "mean_z3_ms": round(float(np.mean(aidd_times)), 3),
            "p95_z3_ms": round(float(np.percentile(aidd_times, 95)), 3),
            "all_times_ms": [round(x, 3) for x in aidd_times],
            "sample_certificates": aidd_examples,
        },
        "4d_dental": {
            "cases": num_cases_per_domain,
            "proved_or_repaired_rate": round(dental_repaired / num_cases_per_domain, 4),
            "mean_z3_ms": round(float(np.mean(dental_times)), 3),
            "p95_z3_ms": round(float(np.percentile(dental_times, 95)), 3),
            "all_times_ms": [round(x, 3) for x in dental_times],
            "sample_certificates": dental_examples,
        },
    }


def run_epistemic_4d_benchmark(
    num_trials: int = 30,
    num_candidates: int = 300,
    budget_usd: float = 8.0,
) -> Dict[str, Any]:
    """Compare Uniform 4D vs Greedy 3D->4D vs Epistemic VoI/$ across randomized 4D campaigns."""
    strategies = ["uniform_4d", "greedy_3d_then_4d", "epistemic_voi"]
    agg: Dict[str, Dict[str, List[float]]] = {s: {"best": [], "regret": [], "e3d": [], "e4d": []} for s in strategies}

    for trial in range(num_trials):
        rng = np.random.default_rng(100 + trial)
        true_scores = np.clip(rng.beta(2.0, 5.0, size=num_candidates), 0.05, 0.99)
        # Plant 3 genuinely strong 4D hits with informative but noisy priors
        hit_indices = rng.choice(num_candidates, size=3, replace=False)
        true_scores[hit_indices] = rng.uniform(0.88, 0.98, size=3)

        # Realistic prior from fast sequence/shape heuristic (noisy correlation with true_quality)
        prior_means = np.clip(0.45 * true_scores + 0.55 * rng.uniform(0.25, 0.70, size=num_candidates), 0.1, 0.9)
        cands = [
            HypothesisCandidate(
                candidate_id=f"cand_{i:03d}",
                domain="4d_aidd" if i % 2 == 0 else "4d_dental",
                prior_mean=float(prior_means[i]),
                prior_std=0.22,
                true_quality=float(true_scores[i]),
            )
            for i in range(num_candidates)
        ]
        for s in strategies:
            res = run_epistemic_voi_allocation(cands, total_budget_usd=budget_usd, strategy=s, seed=200 + trial)
            agg[s]["best"].append(res["best_true_4d_discovered"])
            agg[s]["regret"].append(res["regret"])
            agg[s]["e3d"].append(res["evals_3d"])
            agg[s]["e4d"].append(res["evals_4d"])

    summary: Dict[str, Any] = {}
    for s in strategies:
        summary[s] = {
            "mean_best_4d_quality": round(float(np.mean(agg[s]["best"])), 4),
            "std_best_4d_quality": round(float(np.std(agg[s]["best"])), 4),
            "mean_regret": round(float(np.mean(agg[s]["regret"])), 4),
            "mean_3d_screens": round(float(np.mean(agg[s]["e3d"])), 1),
            "mean_4d_simulations": round(float(np.mean(agg[s]["e4d"])), 1),
        }
    return summary


def main() -> None:
    cegss = run_cegss_4d_repair_benchmark(num_cases_per_domain=50, seed=42)
    epistemic_small = run_epistemic_4d_benchmark(num_trials=30, num_candidates=60, budget_usd=8.0)
    epistemic_large = run_epistemic_4d_benchmark(num_trials=30, num_candidates=300, budget_usd=8.0)
    out = {
        "cegss_z3_4d_repair": cegss,
        "epistemic_voi_small_pool_60": epistemic_small,
        "epistemic_voi_large_pool_300": epistemic_large,
    }

    out_dir = Path(__file__).resolve().parents[2] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "eval_2027_4d.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Generate Figure 3
    try:
        from sci_agent_dsl.benchmarks.make_figures import generate_2027_4d_figure
        generate_2027_4d_figure(out_path, out_dir / "figures")
    except Exception as exc:
        print(f"[Note] Skipped Fig 3 generation: {exc}")

    print("=== 2027 Exp A: Z3 Proof-Carrying 4D Verification & Minimal Repair (CEGSS) ===")
    for dom, stats in cegss.items():
        print(
            f"  - {dom:10s}: Proved/Repaired={stats['proved_or_repaired_rate']*100:.1f}% "
            f"| Mean Z3={stats['mean_z3_ms']:.2f} ms | P95 Z3={stats['p95_z3_ms']:.2f} ms"
        )

    print("\n=== 2027 Exp B1: Small Pool (N=60, $8 budget, 30 trials) ===")
    for s, m in epistemic_small.items():
        print(
            f"  - {s:18s}: Best 4D={m['mean_best_4d_quality']:.4f} +/- {m['std_best_4d_quality']:.4f} "
            f"| Regret={m['mean_regret']:.4f} | 3D={m['mean_3d_screens']:5.1f} | 4D={m['mean_4d_simulations']:4.1f}"
        )

    print("\n=== 2027 Exp B2: Large Virtual Screening Pool (N=300, $8 budget, 30 trials) ===")
    for s, m in epistemic_large.items():
        print(
            f"  - {s:18s}: Best 4D={m['mean_best_4d_quality']:.4f} +/- {m['std_best_4d_quality']:.4f} "
            f"| Regret={m['mean_regret']:.4f} | 3D={m['mean_3d_screens']:5.1f} | 4D={m['mean_4d_simulations']:4.1f}"
        )
    print(f"\nSaved 2027 4D benchmark results to: {out_path}")


if __name__ == "__main__":
    main()
