"""Static verifier for SciAgentDSL workflows (DAG, types, permissions, budgets, domain contracts)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional

import networkx as nx

from sci_agent_dsl.ast_nodes import (
    Diagnostic,
    FaultCategory,
    Severity,
    WorkflowIR,
)
from sci_agent_dsl.domains.aidd import AIDDVerifierPlugin
from sci_agent_dsl.domains.base import DomainVerifierPlugin
from sci_agent_dsl.domains.dental3d import Dental3DVerifierPlugin

_REF_RE = re.compile(r"^\$([A-Za-z0-9_\-]+)(?:\.([A-Za-z0-9_\-]+))?$")


@dataclass
class VerificationReport:
    workflow_name: str
    diagnostics: List[Diagnostic] = field(default_factory=list)
    worst_case_cost_usd: float = 0.0
    worst_case_tokens: int = 0
    critical_path_latency_s: float = 0.0
    total_max_retries: int = 0

    @property
    def is_valid(self) -> bool:
        return not any(d.severity == Severity.ERROR for d in self.diagnostics)

    @property
    def error_categories(self) -> List[str]:
        return sorted({d.category.value for d in self.diagnostics if d.severity == Severity.ERROR})

    def to_dict(self) -> Dict[str, object]:
        return {
            "workflow_name": self.workflow_name,
            "is_valid": self.is_valid,
            "error_count": sum(1 for d in self.diagnostics if d.severity == Severity.ERROR),
            "warning_count": sum(1 for d in self.diagnostics if d.severity == Severity.WARNING),
            "error_categories": self.error_categories,
            "worst_case_cost_usd": round(self.worst_case_cost_usd, 4),
            "worst_case_tokens": self.worst_case_tokens,
            "critical_path_latency_s": round(self.critical_path_latency_s, 3),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


class StaticVerifier:
    """Multi-pass static analyzer for SciAgentDSL WorkflowIR."""

    def __init__(self, plugins: Optional[List[DomainVerifierPlugin]] = None):
        self._plugins: Dict[str, DomainVerifierPlugin] = {}
        default_plugins = plugins if plugins is not None else [
            AIDDVerifierPlugin(),
            Dental3DVerifierPlugin(),
        ]
        for p in default_plugins:
            self._plugins[p.domain_name] = p

    def register_plugin(self, plugin: DomainVerifierPlugin) -> None:
        self._plugins[plugin.domain_name] = plugin

    def verify(self, workflow: WorkflowIR) -> VerificationReport:
        report = VerificationReport(workflow_name=workflow.name)

        # Pass 1: Build DAG, detect missing deps & cycles/deadlocks
        g = nx.DiGraph()
        for sid in workflow.steps:
            g.add_node(sid)
        for sid, step in workflow.steps.items():
            for dep in step.depends_on:
                if dep not in workflow.steps:
                    report.diagnostics.append(
                        Diagnostic(
                            code="DAG_MISSING_DEPENDENCY",
                            category=FaultCategory.TOOL_PERMISSION_OR_UNBOUND,
                            severity=Severity.ERROR,
                            step_id=sid,
                            message=f"Step '{sid}' depends on undefined step '{dep}'.",
                        )
                    )
                else:
                    g.add_edge(dep, sid)

        if not nx.is_directed_acyclic_graph(g):
            cycles = list(nx.simple_cycles(g))
            report.diagnostics.append(
                Diagnostic(
                    code="DAG_CYCLE_DETECTED",
                    category=FaultCategory.CYCLE_OR_DEADLOCK,
                    severity=Severity.ERROR,
                    step_id=cycles[0][0] if cycles else None,
                    message=f"Workflow contains cyclic dependency / deadlock: {cycles[:3]}.",
                )
            )

        # Pass 2: Schema & Type Compatibility across step references ($upstream.output)
        for sid, step in workflow.steps.items():
            for key, val in step.inputs.items():
                if isinstance(val, str):
                    m = _REF_RE.match(val.strip())
                    if m:
                        ref_step_id = m.group(1)
                        if ref_step_id not in workflow.steps:
                            report.diagnostics.append(
                                Diagnostic(
                                    code="SCHEMA_UNBOUND_REF",
                                    category=FaultCategory.TOOL_PERMISSION_OR_UNBOUND,
                                    severity=Severity.ERROR,
                                    step_id=sid,
                                    message=f"Input '{key}' references undefined step '${ref_step_id}'.",
                                )
                            )
                        else:
                            if ref_step_id not in step.depends_on:
                                report.diagnostics.append(
                                    Diagnostic(
                                        code="SCHEMA_IMPLICIT_DEP_MISSING",
                                        category=FaultCategory.SCHEMA_MISMATCH,
                                        severity=Severity.ERROR,
                                        step_id=sid,
                                        message=f"Input '{key}' references '${ref_step_id}' which is not listed in depends_on.",
                                    )
                                )
                            expected_t = step.input_types.get(key)
                            actual_t = workflow.steps[ref_step_id].output_type
                            if expected_t and expected_t != "Any" and actual_t != "Any" and expected_t != actual_t:
                                report.diagnostics.append(
                                    Diagnostic(
                                        code="SCHEMA_TYPE_MISMATCH",
                                        category=FaultCategory.SCHEMA_MISMATCH,
                                        severity=Severity.ERROR,
                                        step_id=sid,
                                        message=(
                                            f"Type mismatch on input '{key}': expected '{expected_t}', "
                                            f"but '${ref_step_id}' produces '{actual_t}'."
                                        ),
                                    )
                                )

        # Pass 3: Tool Permission & Capability Isolation
        global_allowed = set(workflow.allowed_tools)
        for sid, step in workflow.steps.items():
            allowed = set(step.allowed_tools) if step.allowed_tools is not None else global_allowed
            if allowed and step.tool not in allowed:
                report.diagnostics.append(
                    Diagnostic(
                        code="TOOL_PERMISSION_DENIED",
                        category=FaultCategory.TOOL_PERMISSION_OR_UNBOUND,
                        severity=Severity.ERROR,
                        step_id=sid,
                        message=f"Tool '{step.tool}' is not permitted for step '{sid}' (allowed: {sorted(allowed)}).",
                    )
                )

        # Pass 4: Static Worst-Case Budget & Critical-Path Latency Bound
        total_cost = 0.0
        total_tokens = 0
        total_retries = 0
        total_calls = 0
        for step in workflow.steps.values():
            attempts = 1 + max(0, step.max_retries)
            total_cost += step.estimated_cost_usd * attempts
            total_tokens += step.estimated_tokens * attempts
            total_retries += max(0, step.max_retries)
            total_calls += attempts

        report.worst_case_cost_usd = total_cost
        report.worst_case_tokens = total_tokens
        report.total_max_retries = total_retries

        if nx.is_directed_acyclic_graph(g) and len(g.nodes) > 0:
            # Longest path weighted by worst-case step latency
            dist: Dict[str, float] = {}
            for node in nx.topological_sort(g):
                step = workflow.steps[node]
                step_lat = step.estimated_latency_s * (1 + max(0, step.max_retries))
                preds = list(g.predecessors(node))
                best_pred = max((dist[p] for p in preds), default=0.0)
                dist[node] = best_pred + step_lat
            report.critical_path_latency_s = max(dist.values(), default=0.0)

        b = workflow.budget
        if total_cost > b.max_cost_usd:
            report.diagnostics.append(
                Diagnostic(
                    code="BUDGET_COST_OVERFLOW",
                    category=FaultCategory.BUDGET_OVERFLOW,
                    severity=Severity.ERROR,
                    step_id=None,
                    message=f"Worst-case workflow cost ${total_cost:.3f} exceeds budget ${b.max_cost_usd:.3f}.",
                )
            )
        if total_tokens > b.max_tokens:
            report.diagnostics.append(
                Diagnostic(
                    code="BUDGET_TOKEN_OVERFLOW",
                    category=FaultCategory.BUDGET_OVERFLOW,
                    severity=Severity.ERROR,
                    step_id=None,
                    message=f"Worst-case token usage {total_tokens} exceeds budget {b.max_tokens}.",
                )
            )
        if report.critical_path_latency_s > b.max_wall_seconds:
            report.diagnostics.append(
                Diagnostic(
                    code="BUDGET_LATENCY_OVERFLOW",
                    category=FaultCategory.BUDGET_OVERFLOW,
                    severity=Severity.ERROR,
                    step_id=None,
                    message=(
                        f"Critical-path worst-case latency {report.critical_path_latency_s:.1f}s "
                        f"exceeds wall-clock budget {b.max_wall_seconds:.1f}s."
                    ),
                )
            )
        if total_calls > b.max_tool_calls:
            report.diagnostics.append(
                Diagnostic(
                    code="BUDGET_TOOL_CALL_OVERFLOW",
                    category=FaultCategory.BUDGET_OVERFLOW,
                    severity=Severity.ERROR,
                    step_id=None,
                    message=f"Worst-case tool calls ({total_calls}) exceed budget ({b.max_tool_calls}).",
                )
            )

        # Pass 5: Domain-Invariant Contracts
        for sid, step in workflow.steps.items():
            for contract in step.contracts:
                plugin = self._plugins.get(contract.domain)
                if plugin is not None:
                    report.diagnostics.extend(plugin.verify_contract(workflow, step, contract))

        return report
