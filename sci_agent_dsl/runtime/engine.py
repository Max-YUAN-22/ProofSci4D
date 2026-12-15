"""End-to-end SciAgentDSL v2 Execution Engine with static verification, ATSLP & HCMPL."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
import re
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import networkx as nx

from sci_agent_dsl.ast_nodes import StepSpec, WorkflowIR
from sci_agent_dsl.runtime.cache import HCMPLCache
from sci_agent_dsl.runtime.scheduler import ATSLPScheduler, SchedulerConfig
from sci_agent_dsl.verifier import StaticVerifier, VerificationReport

ToolFn = Callable[[StepSpec, Dict[str, Any]], Tuple[Any, Dict[str, Any]]]
_REF_RE = re.compile(r"^\$([A-Za-z0-9_\-]+)(?:\.([A-Za-z0-9_\-]+))?$")


@dataclass
class ExecutionResult:
    workflow_name: str
    status: str  # "COMPLETED", "REJECTED_STATICALLY", "BUDGET_ABORTED", "FAILED"
    verification: Optional[VerificationReport] = None
    outputs: Dict[str, Any] = field(default_factory=dict)
    step_traces: List[Dict[str, Any]] = field(default_factory=list)
    wall_time_s: float = 0.0
    simulated_compute_s: float = 0.0
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    tool_calls_executed: int = 0
    cache_hits: int = 0
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workflow_name": self.workflow_name,
            "status": self.status,
            "wall_time_s": round(self.wall_time_s, 4),
            "simulated_compute_s": round(self.simulated_compute_s, 4),
            "total_cost_usd": round(self.total_cost_usd, 4),
            "total_tokens": self.total_tokens,
            "tool_calls_executed": self.tool_calls_executed,
            "cache_hits": self.cache_hits,
            "error_message": self.error_message,
        }


class ExecutionEngine:
    """Executes verified SciAgentDSL workflows with parallel ATSLP scheduling and HCMPL caching."""

    def __init__(
        self,
        tool_registry: Dict[str, ToolFn],
        verifier: Optional[StaticVerifier] = None,
        scheduler_config: Optional[SchedulerConfig] = None,
        cache: Optional[HCMPLCache] = None,
        enable_static_verify: bool = True,
    ):
        self.tool_registry = tool_registry
        self.verifier = verifier or StaticVerifier()
        self.scheduler = ATSLPScheduler(scheduler_config)
        self.cache = cache if cache is not None else HCMPLCache()
        self.enable_static_verify = enable_static_verify

    def run(self, workflow: WorkflowIR) -> ExecutionResult:
        t0 = time.perf_counter()

        ver_report: Optional[VerificationReport] = None
        if self.enable_static_verify:
            ver_report = self.verifier.verify(workflow)
            if not ver_report.is_valid:
                return ExecutionResult(
                    workflow_name=workflow.name,
                    status="REJECTED_STATICALLY",
                    verification=ver_report,
                    wall_time_s=time.perf_counter() - t0,
                    error_message="; ".join(
                        d.message for d in ver_report.diagnostics if d.severity.value == "ERROR"
                    ),
                )

        g = self.scheduler.build_graph(workflow)
        if not nx.is_directed_acyclic_graph(g):
            return ExecutionResult(
                workflow_name=workflow.name,
                status="FAILED",
                verification=ver_report,
                wall_time_s=time.perf_counter() - t0,
                error_message="Runtime cycle detected in workflow graph.",
            )

        b_levels = self.scheduler.compute_bottom_levels(workflow, g)
        outputs: Dict[str, Any] = {}
        traces: List[Dict[str, Any]] = []
        completed: Set[str] = set()
        in_flight: Dict[Future, str] = {}
        remaining: Set[str] = set(workflow.steps.keys())

        total_cost = 0.0
        total_tokens = 0
        total_sim_compute = 0.0
        tool_calls = 0
        cache_hits = 0

        workers = max(1, self.scheduler.config.workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while remaining or in_flight:
                ready = [
                    sid for sid in remaining
                    if all(dep in completed for dep in workflow.steps[sid].depends_on)
                ]
                if ready:
                    resolved_map = {
                        sid: self._resolve_inputs(workflow.steps[sid].inputs, outputs)
                        for sid in ready
                    }
                    ordered = self.scheduler.rank_ready_steps(
                        ready, workflow, b_levels, self.cache, resolved_map
                    )
                    for sid in ordered:
                        if len(in_flight) >= workers:
                            break
                        remaining.remove(sid)
                        fut = pool.submit(
                            self._run_single_step,
                            workflow.steps[sid],
                            resolved_map[sid],
                        )
                        in_flight[fut] = sid

                if not in_flight:
                    return ExecutionResult(
                        workflow_name=workflow.name,
                        status="FAILED",
                        verification=ver_report,
                        outputs=outputs,
                        step_traces=traces,
                        wall_time_s=time.perf_counter() - t0,
                        error_message="Deadlock: no ready tasks and nothing in flight.",
                    )

                done, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                for fut in done:
                    sid = in_flight.pop(fut)
                    out_val, meta = fut.result()
                    outputs[sid] = out_val
                    completed.add(sid)
                    traces.append(meta)

                    if meta["cache_hit"]:
                        cache_hits += 1
                    else:
                        tool_calls += 1
                    total_cost += meta["cost_usd"]
                    total_tokens += meta["tokens"]
                    total_sim_compute += meta["compute_s"]

                    if (
                        total_cost > workflow.budget.max_cost_usd
                        or total_tokens > workflow.budget.max_tokens
                    ):
                        return ExecutionResult(
                            workflow_name=workflow.name,
                            status="BUDGET_ABORTED",
                            verification=ver_report,
                            outputs=outputs,
                            step_traces=traces,
                            wall_time_s=time.perf_counter() - t0,
                            simulated_compute_s=total_sim_compute,
                            total_cost_usd=total_cost,
                            total_tokens=total_tokens,
                            tool_calls_executed=tool_calls,
                            cache_hits=cache_hits,
                            error_message="Runtime budget exceeded during execution.",
                        )

        return ExecutionResult(
            workflow_name=workflow.name,
            status="COMPLETED",
            verification=ver_report,
            outputs=outputs,
            step_traces=traces,
            wall_time_s=time.perf_counter() - t0,
            simulated_compute_s=total_sim_compute,
            total_cost_usd=total_cost,
            total_tokens=total_tokens,
            tool_calls_executed=tool_calls,
            cache_hits=cache_hits,
        )

    def _resolve_inputs(self, raw_inputs: Dict[str, Any], outputs: Dict[str, Any]) -> Dict[str, Any]:
        resolved: Dict[str, Any] = {}
        for k, v in raw_inputs.items():
            if isinstance(v, str):
                m = _REF_RE.match(v.strip())
                if m and m.group(1) in outputs:
                    upstream_val = outputs[m.group(1)]
                    field_name = m.group(2)
                    if field_name and isinstance(upstream_val, dict) and field_name in upstream_val:
                        resolved[k] = upstream_val[field_name]
                    else:
                        resolved[k] = upstream_val
                    continue
            resolved[k] = v
        return resolved

    def _run_single_step(self, step: StepSpec, inputs: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        t0 = time.perf_counter()
        use_cache = self.scheduler.config.enable_cache and step.pure

        if use_cache:
            res = self.cache.lookup(step.tool, inputs, step.prompt_prefix)
            if res.hit:
                if res.tier == "L1_EXACT":
                    self.cache.record_savings(
                        step.estimated_latency_s, step.estimated_cost_usd, step.estimated_tokens
                    )
                    return res.value, {
                        "step_id": step.step_id,
                        "tool": step.tool,
                        "cache_hit": True,
                        "cache_tier": "L1_EXACT",
                        "cost_usd": 0.0,
                        "tokens": 0,
                        "compute_s": 0.001,
                        "wall_s": time.perf_counter() - t0,
                    }
                # L2 prefix hit saves prompt-prefix tokens/cost proportionally
                discount = 0.55 * res.prefix_match_ratio
                saved_c = step.estimated_cost_usd * discount
                saved_tok = int(step.estimated_tokens * discount)
                saved_lat = step.estimated_latency_s * (0.35 * res.prefix_match_ratio)
                self.cache.record_savings(saved_lat, saved_c, saved_tok)
                fn = self.tool_registry.get(step.tool)
                out_val, tool_meta = fn(step, inputs) if fn else ({"status": "ok"}, {})
                self.cache.put(step.tool, inputs, out_val, step.prompt_prefix)
                return out_val, {
                    "step_id": step.step_id,
                    "tool": step.tool,
                    "cache_hit": True,
                    "cache_tier": "L2_PREFIX",
                    "cost_usd": max(0.0, tool_meta.get("cost_usd", step.estimated_cost_usd) - saved_c),
                    "tokens": max(0, tool_meta.get("tokens", step.estimated_tokens) - saved_tok),
                    "compute_s": max(0.001, tool_meta.get("compute_s", step.estimated_latency_s) - saved_lat),
                    "wall_s": time.perf_counter() - t0,
                }

        fn = self.tool_registry.get(step.tool)
        if fn is None:
            raise KeyError(f"Tool '{step.tool}' is not registered in ExecutionEngine.")
        out_val, tool_meta = fn(step, inputs)
        if use_cache:
            self.cache.put(step.tool, inputs, out_val, step.prompt_prefix)

        return out_val, {
            "step_id": step.step_id,
            "tool": step.tool,
            "cache_hit": False,
            "cache_tier": "MISS",
            "cost_usd": float(tool_meta.get("cost_usd", step.estimated_cost_usd)),
            "tokens": int(tool_meta.get("tokens", step.estimated_tokens)),
            "compute_s": float(tool_meta.get("compute_s", step.estimated_latency_s)),
            "wall_s": time.perf_counter() - t0,
        }
