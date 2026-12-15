"""RQ2/RQ3: Realistic Multi-Round Scientific Workload & Baseline/Ablation Suite."""

from __future__ import annotations

import hashlib
import random
import time
from typing import Any, Dict, List, Tuple

from sci_agent_dsl.ast_nodes import StepSpec, WorkflowIR
from sci_agent_dsl.benchmarks.fault_suite import (
    make_valid_aidd_workflow,
    make_valid_dental_workflow,
)
from sci_agent_dsl.parser import parse_workflow
from sci_agent_dsl.runtime.cache import HCMPLCache
from sci_agent_dsl.runtime.engine import ExecutionEngine, ExecutionResult
from sci_agent_dsl.runtime.scheduler import SchedulerConfig


def build_local_scientific_tools(scale_sleep: float = 0.002) -> Dict[str, Any]:
    """Deterministic local scientific tool executors (CPU-friendly, scaled latency)."""

    def _exec(step: StepSpec, inputs: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        # Proportional micro-sleep so parallel critical-path scheduling yields real wall-clock speedups
        time.sleep(step.estimated_latency_s * scale_sleep)
        sig = hashlib.md5(f"{step.tool}:{sorted(inputs.items())}".encode("utf-8")).hexdigest()[:8]
        return (
            {"tool": step.tool, "artifact_id": sig, "ok": True},
            {
                "cost_usd": step.estimated_cost_usd,
                "tokens": step.estimated_tokens,
                "compute_s": step.estimated_latency_s,
            },
        )

    tool_names = [
        "fetch_pdb",
        "rfd4_binder",
        "rdkit_filter",
        "vina_dock",
        "amp_score",
        "load_ios_mesh",
        "segment_cbct",
        "plan_4d_ortho",
        "verify_occlusion",
    ]
    return {name: _exec for name in tool_names}


def build_iterative_campaign(num_aidd: int = 15, num_dental: int = 15, seed: int = 42) -> List[WorkflowIR]:
    """Build a 30-workflow multi-round campaign with realistic target/arch reuse and 20% injected faults."""
    rng = random.Random(seed)
    workflows: List[WorkflowIR] = []

    for i in range(num_aidd):
        # Reuse targets & ligands realistically across iterative design rounds
        base_idx = i % 4
        spec = make_valid_aidd_workflow(base_idx, rng)
        spec["name"] = f"campaign_aidd_round_{i:02d}"
        # Vary docking step seed every round while keeping target fetch & ligand filter reusable
        spec["steps"][3]["inputs"]["round_seed"] = i
        if i % 5 == 4:
            # Inject a realistic LLM-generated scientific fault (20% of rounds)
            spec["steps"][1]["inputs"]["contig"] = "50-120, /0, A17-999"
        workflows.append(parse_workflow(spec))

    for i in range(num_dental):
        base_idx = i % 4
        spec = make_valid_dental_workflow(base_idx, rng)
        spec["name"] = f"campaign_dental_round_{i:02d}"
        spec["steps"][3]["inputs"]["round_seed"] = i
        if i % 5 == 4:
            # Inject a realistic 3D collision fault (20% of rounds)
            spec["steps"][3]["inputs"]["teeth_poses"][1]["center"] = [4.5, 0.0, 0.0]
        workflows.append(parse_workflow(spec))

    return workflows


def run_baseline_suite(
    workflows: List[WorkflowIR],
    tools_override: Dict[str, Any] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run all 6 baselines & ablations on the exact same 30-workflow scientific campaign."""
    tools = tools_override if tools_override is not None else build_local_scientific_tools(scale_sleep=0.002)

    configs: List[Tuple[str, bool, SchedulerConfig]] = [
        (
            "ReAct_Unconstrained",
            False,
            SchedulerConfig(workers=1, enable_critical_path=False, enable_cache_affinity=False, enable_cache=False),
        ),
        (
            "LangGraph_Style",
            False,
            SchedulerConfig(workers=2, enable_critical_path=False, enable_cache_affinity=False, enable_cache=False),
        ),
        (
            "AutoGen_Style",
            False,
            SchedulerConfig(workers=4, enable_critical_path=False, enable_cache_affinity=False, enable_cache=False),
        ),
        (
            "SciAgentDSL_NoCache",
            True,
            SchedulerConfig(workers=4, enable_critical_path=True, enable_cache_affinity=False, enable_cache=False),
        ),
        (
            "SciAgentDSL_NoATSLP",
            True,
            SchedulerConfig(workers=4, enable_critical_path=False, enable_cache_affinity=False, enable_cache=True),
        ),
        (
            "SciAgentDSL_Full",
            True,
            SchedulerConfig(workers=4, enable_critical_path=True, enable_cache_affinity=True, enable_cache=True),
        ),
    ]

    summary: Dict[str, Dict[str, Any]] = {}
    for label, static_verify, sched_cfg in configs:
        shared_cache = HCMPLCache()
        engine = ExecutionEngine(
            tool_registry=tools,
            scheduler_config=sched_cfg,
            cache=shared_cache,
            enable_static_verify=static_verify,
        )

        wall_total = 0.0
        sim_compute_total = 0.0
        cost_total = 0.0
        tokens_total = 0
        tool_calls_total = 0
        cache_hits_total = 0
        rejected_static = 0
        silent_fault_leaks = 0
        completed_valid = 0

        for wf in workflows:
            # Ground truth: whether this workflow contains an injected fault
            is_faulty = wf.name.endswith("_04") or wf.name.endswith("_09") or wf.name.endswith("_14")
            res: ExecutionResult = engine.run(wf)
            wall_total += res.wall_time_s
            sim_compute_total += res.simulated_compute_s
            cost_total += res.total_cost_usd
            tokens_total += res.total_tokens
            tool_calls_total += res.tool_calls_executed
            cache_hits_total += res.cache_hits
            if res.status == "REJECTED_STATICALLY":
                rejected_static += 1
            elif res.status == "COMPLETED":
                if is_faulty:
                    silent_fault_leaks += 1
                else:
                    completed_valid += 1

        summary[label] = {
            "completed_valid": completed_valid,
            "rejected_statically": rejected_static,
            "silent_fault_leaks": silent_fault_leaks,
            "total_wall_ms": round(wall_total * 1000.0, 2),
            "simulated_compute_s": round(sim_compute_total, 2),
            "total_cost_usd": round(cost_total, 4),
            "total_tokens": tokens_total,
            "tool_calls_executed": tool_calls_total,
            "cache_hits": cache_hits_total,
            "cache_hit_rate": shared_cache.stats()["hit_rate"] if sched_cfg.enable_cache else 0.0,
        }

    return summary
