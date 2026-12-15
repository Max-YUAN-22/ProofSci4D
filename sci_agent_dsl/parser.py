"""Declarative parser converting SciAgentDSL YAML/dict specs into typed WorkflowIR."""

from __future__ import annotations

from typing import Any, Dict, Union
import yaml

from sci_agent_dsl.ast_nodes import BudgetSpec, ContractSpec, StepSpec, WorkflowIR


def parse_workflow(source: Union[str, Dict[str, Any]]) -> WorkflowIR:
    """Parse a YAML string or Python dict into a WorkflowIR."""
    if isinstance(source, str):
        raw = yaml.safe_load(source)
        if not isinstance(raw, dict):
            raise ValueError("Workflow DSL source must parse to a mapping/dict.")
    elif isinstance(source, dict):
        raw = source
    else:
        raise TypeError(f"Unsupported workflow source type: {type(source).__name__}")

    name = str(raw.get("name", "unnamed_workflow"))
    domain = str(raw.get("domain", "generic"))
    version = str(raw.get("version", "2.0"))
    allowed_tools = list(raw.get("allowed_tools", []))
    metadata = dict(raw.get("metadata", {}))

    budget_raw = raw.get("budget", {}) or {}
    budget = BudgetSpec(
        max_cost_usd=float(budget_raw.get("max_cost_usd", 10.0)),
        max_tokens=int(budget_raw.get("max_tokens", 100_000)),
        max_wall_seconds=float(budget_raw.get("max_wall_seconds", 600.0)),
        max_retries_total=int(budget_raw.get("max_retries_total", 10)),
        max_tool_calls=int(budget_raw.get("max_tool_calls", 50)),
    )

    steps_raw = raw.get("steps", [])
    steps: Dict[str, StepSpec] = {}
    if isinstance(steps_raw, list):
        for item in steps_raw:
            step = _parse_step(item, default_domain=domain)
            if step.step_id in steps:
                raise ValueError(f"Duplicate step_id detected: '{step.step_id}'")
            steps[step.step_id] = step
    elif isinstance(steps_raw, dict):
        for sid, item in steps_raw.items():
            merged = dict(item or {})
            merged.setdefault("id", sid)
            step = _parse_step(merged, default_domain=domain)
            steps[step.step_id] = step
    else:
        raise ValueError("'steps' must be a list or mapping.")

    return WorkflowIR(
        name=name,
        domain=domain,
        version=version,
        budget=budget,
        steps=steps,
        allowed_tools=allowed_tools,
        metadata=metadata,
    )


def _parse_step(item: Dict[str, Any], default_domain: str) -> StepSpec:
    step_id = str(item.get("id") or item.get("step_id") or "")
    if not step_id:
        raise ValueError("Every step must specify a non-empty 'id'.")

    contracts = []
    for c in item.get("contracts", []) or []:
        contracts.append(
            ContractSpec(
                domain=str(c.get("domain", item.get("domain", default_domain))),
                rule=str(c.get("rule", "")),
                params=dict(c.get("params", {}) or {}),
            )
        )

    return StepSpec(
        step_id=step_id,
        agent=str(item.get("agent", "default_agent")),
        tool=str(item.get("tool", "noop")),
        domain=str(item.get("domain", default_domain)),
        inputs=dict(item.get("inputs", {}) or {}),
        input_types=dict(item.get("input_types", {}) or {}),
        output_type=str(item.get("output_type", "Any")),
        depends_on=list(item.get("depends_on", []) or []),
        contracts=contracts,
        estimated_cost_usd=float(item.get("estimated_cost_usd", 0.01)),
        estimated_tokens=int(item.get("estimated_tokens", 500)),
        estimated_latency_s=float(item.get("estimated_latency_s", 1.0)),
        max_retries=int(item.get("max_retries", 1)),
        priority=int(item.get("priority", 0)),
        pure=bool(item.get("pure", True)),
        cache_key_fields=list(item.get("cache_key_fields", []) or []),
        prompt_prefix=str(item.get("prompt_prefix", "")),
        allowed_tools=list(item["allowed_tools"]) if "allowed_tools" in item and item["allowed_tools"] is not None else None,
    )
