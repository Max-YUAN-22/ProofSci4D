"""RQ3: High-Concurrency Wide-DAG ATSLP Critical-Path Scheduling Benchmark."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

from sci_agent_dsl.ast_nodes import StepSpec, WorkflowIR
from sci_agent_dsl.parser import parse_workflow
from sci_agent_dsl.runtime.cache import HCMPLCache
from sci_agent_dsl.runtime.engine import ExecutionEngine
from sci_agent_dsl.runtime.scheduler import SchedulerConfig


def build_wide_heterogeneous_dag(num_fast_branches: int = 12, num_heavy_chains: int = 3) -> WorkflowIR:
    """Build a wide heterogeneous scientific DAG where critical-path scheduling beats FIFO.

    - `num_fast_branches` short independent branches (e.g. fast RDKit / FDI checks, 0.2s each)
      listed FIRST in the workflow (so naive FIFO runs them before heavy chains).
    - `num_heavy_chains` deep multi-stage critical chains (e.g. 3D conformer -> docking -> MD /
      4D orthodontic collision chains, 4 stages x 1.2s = 4.8s each) listed AFTER fast branches.
    - Final aggregation node joining all branches.
    """
    steps: List[Dict[str, Any]] = []
    leaf_ids: List[str] = []

    # Fast branches first (adversarial to FIFO / insertion-order schedulers!)
    for i in range(num_fast_branches):
        sid = f"a_fast_screen_{i:02d}"
        steps.append(
            {
                "id": sid,
                "agent": "fast_agent",
                "tool": "fast_op",
                "estimated_latency_s": 0.25,
                "estimated_cost_usd": 0.005,
                "estimated_tokens": 150,
                "pure": False,  # isolate pure scheduling effect without cache confounding
            }
        )
        leaf_ids.append(sid)

    # Deep heavy critical chains listed last
    for c in range(num_heavy_chains):
        prev = None
        for stage in range(4):
            sid = f"z_heavy_chain_{c}_stage_{stage}"
            steps.append(
                {
                    "id": sid,
                    "agent": "heavy_agent",
                    "tool": "heavy_op",
                    "depends_on": [prev] if prev else [],
                    "estimated_latency_s": 1.2,
                    "estimated_cost_usd": 0.05,
                    "estimated_tokens": 600,
                    "pure": False,
                }
            )
            prev = sid
        if prev:
            leaf_ids.append(prev)

    steps.append(
        {
            "id": "zzz_aggregate_pareto",
            "agent": "aggregator",
            "tool": "fast_op",
            "depends_on": leaf_ids,
            "estimated_latency_s": 0.2,
            "estimated_cost_usd": 0.01,
            "estimated_tokens": 200,
            "pure": False,
        }
    )

    return parse_workflow(
        {
            "name": f"wide_heterogeneous_dag_{num_fast_branches}x{num_heavy_chains}",
            "domain": "hybrid",
            "allowed_tools": ["fast_op", "heavy_op"],
            "budget": {
                "max_cost_usd": 20.0,
                "max_tokens": 200000,
                "max_wall_seconds": 300.0,
                "max_tool_calls": 200,
            },
            "steps": steps,
        }
    )


def run_wide_dag_benchmark(trials: int = 5, scale_sleep: float = 0.015) -> Dict[str, Any]:
    """Compare FIFO vs ATSLP critical-path scheduling across workers=2 and workers=4."""
    wf = build_wide_heterogeneous_dag(num_fast_branches=12, num_heavy_chains=3)

    def _op(step: StepSpec, inputs: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        time.sleep(step.estimated_latency_s * scale_sleep)
        return ({"ok": True}, {"cost_usd": step.estimated_cost_usd, "tokens": step.estimated_tokens, "compute_s": step.estimated_latency_s})

    tools = {"fast_op": _op, "heavy_op": _op}
    results: Dict[str, Any] = {}

    for workers in (2, 4):
        fifo_times: List[float] = []
        atslp_times: List[float] = []
        for _ in range(trials):
            eng_fifo = ExecutionEngine(
                tool_registry=tools,
                scheduler_config=SchedulerConfig(
                    workers=workers,
                    enable_critical_path=False,
                    enable_cache_affinity=False,
                    enable_cache=False,
                ),
                cache=HCMPLCache(),
                enable_static_verify=True,
            )
            fifo_times.append(eng_fifo.run(wf).wall_time_s * 1000.0)

            eng_atslp = ExecutionEngine(
                tool_registry=tools,
                scheduler_config=SchedulerConfig(
                    workers=workers,
                    enable_critical_path=True,
                    enable_cache_affinity=True,
                    enable_cache=False,
                ),
                cache=HCMPLCache(),
                enable_static_verify=True,
            )
            atslp_times.append(eng_atslp.run(wf).wall_time_s * 1000.0)

        mean_fifo = sum(fifo_times) / len(fifo_times)
        mean_atslp = sum(atslp_times) / len(atslp_times)
        speedup_pct = (mean_fifo - mean_atslp) / mean_fifo * 100.0 if mean_fifo > 0 else 0.0
        results[f"workers_{workers}"] = {
            "fifo_mean_ms": round(mean_fifo, 2),
            "atslp_mean_ms": round(mean_atslp, 2),
            "makespan_reduction_pct": round(speedup_pct, 2),
        }

    return results
