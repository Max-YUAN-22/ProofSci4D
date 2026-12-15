"""ATSLP v2: Critical-Path, Cache-Affinity, Budget-Aware DAG Scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx

from sci_agent_dsl.ast_nodes import StepSpec, WorkflowIR
from sci_agent_dsl.runtime.cache import HCMPLCache


@dataclass
class SchedulerConfig:
    workers: int = 4
    alpha_critical_path: float = 1.0
    beta_cache_affinity: float = 2.0
    gamma_priority: float = 0.5
    enable_critical_path: bool = True
    enable_cache_affinity: bool = True
    enable_cache: bool = True


class ATSLPScheduler:
    """Computes static bottom-level critical-path priorities and dynamic ready-queue order."""

    def __init__(self, config: Optional[SchedulerConfig] = None):
        self.config = config or SchedulerConfig()

    def build_graph(self, workflow: WorkflowIR) -> nx.DiGraph:
        g = nx.DiGraph()
        for sid in workflow.steps:
            g.add_node(sid)
        for sid, step in workflow.steps.items():
            for dep in step.depends_on:
                if dep in workflow.steps:
                    g.add_edge(dep, sid)
        return g

    def compute_bottom_levels(self, workflow: WorkflowIR, g: nx.DiGraph) -> Dict[str, float]:
        """b_level(u) = latency(u) + max_{v in succ(u)} b_level(v)."""
        b_level: Dict[str, float] = {}
        for node in reversed(list(nx.topological_sort(g))):
            step = workflow.steps[node]
            succs = list(g.successors(node))
            max_succ = max((b_level[s] for s in succs), default=0.0)
            b_level[node] = step.estimated_latency_s + max_succ
        return b_level

    def rank_ready_steps(
        self,
        ready_ids: List[str],
        workflow: WorkflowIR,
        b_levels: Dict[str, float],
        cache: Optional[HCMPLCache],
        resolved_inputs_map: Dict[str, Dict[str, object]],
    ) -> List[str]:
        """Order ready steps by descending composite ATSLP score."""
        scored: List[Tuple[float, str]] = []
        for sid in ready_ids:
            step: StepSpec = workflow.steps[sid]
            cp_score = b_levels.get(sid, 0.0) if self.config.enable_critical_path else 0.0
            aff_score = 0.0
            if self.config.enable_cache_affinity and self.config.enable_cache and cache is not None and step.pure:
                aff_score = cache.probe_affinity(step.tool, resolved_inputs_map.get(sid, step.inputs), step.prompt_prefix)
            score = (
                self.config.alpha_critical_path * cp_score
                + self.config.beta_cache_affinity * aff_score
                + self.config.gamma_priority * float(step.priority)
            )
            scored.append((score, sid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [sid for _, sid in scored]
