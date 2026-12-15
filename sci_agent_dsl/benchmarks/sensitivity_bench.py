"""Sensitivity & Scalability Ablation Suite + Figure 5 Generator for ProofSci4D."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sci_agent_dsl.benchmarks.baselines import build_iterative_campaign
from sci_agent_dsl.benchmarks.real_data_4d_bench import evaluate_real_bace_multifidelity
from sci_agent_dsl.benchmarks.wide_dag_bench import build_wide_heterogeneous_dag
from sci_agent_dsl.runtime.cache import HCMPLCache
from sci_agent_dsl.runtime.engine import ExecutionEngine
from sci_agent_dsl.runtime.scheduler import SchedulerConfig
from sci_agent_dsl.tools.real_science import build_real_scientific_tools
import time


def run_cache_capacity_sensitivity() -> Dict[str, Any]:
    campaign = build_iterative_campaign(num_aidd=15, num_dental=15, seed=42)
    tools = build_real_scientific_tools()
    capacities = [8, 16, 32, 64, 256]
    out: Dict[str, Any] = {}
    for cap in capacities:
        cache = HCMPLCache(l1_capacity=cap, l2_capacity=cap)
        eng = ExecutionEngine(
            tool_registry=tools,
            scheduler_config=SchedulerConfig(workers=4, enable_critical_path=True, enable_cache_affinity=True, enable_cache=True),
            cache=cache,
            enable_static_verify=True,
        )
        cost = 0.0
        for wf in campaign:
            res = eng.run(wf)
            cost += res.total_cost_usd
        out[str(cap)] = {
            "hit_rate": cache.stats()["hit_rate"],
            "total_cost_usd": round(cost, 4),
        }
    return out


def run_dag_width_scaling(trials: int = 3, scale_sleep: float = 0.01) -> Dict[str, Any]:
    widths = [8, 16, 24, 32]
    out: Dict[str, Any] = {}
    for w_branches in widths:
        wf = build_wide_heterogeneous_dag(num_fast_branches=w_branches, num_heavy_chains=3)

        def _op(step, inputs):
            time.sleep(step.estimated_latency_s * scale_sleep)
            return ({"ok": True}, {"cost_usd": step.estimated_cost_usd, "tokens": step.estimated_tokens, "compute_s": step.estimated_latency_s})

        tools = {"fast_op": _op, "heavy_op": _op}
        fifo_ms, atslp_ms = [], []
        for _ in range(trials):
            e1 = ExecutionEngine(tools, scheduler_config=SchedulerConfig(workers=2, enable_critical_path=False, enable_cache_affinity=False, enable_cache=False), cache=HCMPLCache())
            fifo_ms.append(e1.run(wf).wall_time_s * 1000.0)
            e2 = ExecutionEngine(tools, scheduler_config=SchedulerConfig(workers=2, enable_critical_path=True, enable_cache_affinity=True, enable_cache=False), cache=HCMPLCache())
            atslp_ms.append(e2.run(wf).wall_time_s * 1000.0)
        mf, ma = float(np.mean(fifo_ms)), float(np.mean(atslp_ms))
        out[str(w_branches)] = {
            "fifo_ms": round(mf, 2),
            "atslp_ms": round(ma, 2),
            "reduction_pct": round((mf - ma) / mf * 100.0, 2),
        }
    return out


def run_bace_budget_curve(bace_csv: Path) -> Dict[str, Any]:
    budgets = [4.0, 6.0, 8.0, 12.0, 16.0]
    out: Dict[str, Any] = {}
    for b in budgets:
        res = evaluate_real_bace_multifidelity(bace_csv, num_trials=15, pool_size=250, budget_usd=b, seed=42)
        out[str(int(b))] = {
            "uniform_4d": res["strategies"]["uniform_4d"]["mean_best_pIC50"],
            "greedy_3d_then_4d": res["strategies"]["greedy_3d_then_4d"]["mean_best_pIC50"],
            "epistemic_tanimoto_gp": res["strategies"]["epistemic_tanimoto_gp"]["mean_best_pIC50"],
        }
    return out


def make_fig5(data: Dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "figure.dpi": 300})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6))

    # (a) Cache capacity sensitivity
    caps = [int(k) for k in data["cache_capacity"].keys()]
    hits = [data["cache_capacity"][str(c)]["hit_rate"] * 100.0 for c in caps]
    costs = [data["cache_capacity"][str(c)]["total_cost_usd"] for c in caps]
    axes[0].plot(caps, hits, marker="o", color="#1d4e89", linewidth=2, label="Hit Rate (%)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("HCMPL L1/L2 Capacity")
    axes[0].set_ylabel("Cache Hit Rate (%)")
    axes[0].set_title("(a) HCMPL Capacity Sensitivity")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # (b) DAG width scaling (ATSLP vs FIFO)
    ws = [int(k) for k in data["dag_width_scaling"].keys()]
    f_vals = [data["dag_width_scaling"][str(w)]["fifo_ms"] for w in ws]
    a_vals = [data["dag_width_scaling"][str(w)]["atslp_ms"] for w in ws]
    axes[1].plot(ws, f_vals, marker="s", linestyle="--", color="#8c8c8c", linewidth=2, label="FIFO")
    axes[1].plot(ws, a_vals, marker="o", color="#1d4e89", linewidth=2, label="ATSLP (Ours)")
    axes[1].set_xlabel("Concurrent Fast Branches")
    axes[1].set_ylabel("Mean Makespan (ms)")
    axes[1].set_title("(b) Wide-DAG Scalability (2 Workers)")
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    # (c) Real MoleculeNet BACE-1 budget curve
    bs = [int(k) for k in data["bace_budget_curve"].keys()]
    u_vals = [data["bace_budget_curve"][str(b)]["uniform_4d"] for b in bs]
    g_vals = [data["bace_budget_curve"][str(b)]["greedy_3d_then_4d"] for b in bs]
    e_vals = [data["bace_budget_curve"][str(b)]["epistemic_tanimoto_gp"] for b in bs]
    axes[2].plot(bs, u_vals, marker="s", linestyle="--", color="#8c8c8c", linewidth=2, label="Uniform 4D")
    axes[2].plot(bs, g_vals, marker="^", linestyle=":", color="#c1121f", linewidth=2, label="Greedy 3D->4D")
    axes[2].plot(bs, e_vals, marker="o", color="#1d4e89", linewidth=2.2, label="Tanimoto-GP VoI/$")
    axes[2].set_xlabel("Compute Budget (USD)")
    axes[2].set_ylabel("Best Confirmed Wet-Lab pIC50")
    axes[2].set_title("(c) Real BACE-1 Budget Curve (N=250)")
    axes[2].legend(frameon=True, loc="lower right")
    axes[2].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(out_dir / "fig5_sensitivity_and_scalability.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig5_sensitivity_and_scalability.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data = {
        "cache_capacity": run_cache_capacity_sensitivity(),
        "dag_width_scaling": run_dag_width_scaling(trials=3, scale_sleep=0.01),
        "bace_budget_curve": run_bace_budget_curve(root / "data" / "moleculenet" / "bace.csv"),
    }
    out_path = root / "results" / "eval_sensitivity.json"
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    make_fig5(data, root / "results" / "figures")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
