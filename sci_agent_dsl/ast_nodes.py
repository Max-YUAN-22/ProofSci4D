"""Formal AST and Intermediate Representation (IR) for SciAgentDSL v2."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class Severity(str, Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"


class FaultCategory(str, Enum):
    SCHEMA_MISMATCH = "schema_mismatch"
    CYCLE_OR_DEADLOCK = "cycle_or_deadlock"
    BUDGET_OVERFLOW = "budget_overflow"
    AIDD_CHEMISTRY_OR_CONTIG = "aidd_chemistry_or_contig"
    DENTAL_GEOMETRY_OR_KINEMATICS = "dental_geometry_or_kinematics"
    TOOL_PERMISSION_OR_UNBOUND = "tool_permission_or_unbound"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    category: FaultCategory
    severity: Severity
    step_id: Optional[str]
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "category": self.category.value,
            "severity": self.severity.value,
            "step_id": self.step_id,
            "message": self.message,
        }


@dataclass
class BudgetSpec:
    max_cost_usd: float = 10.0
    max_tokens: int = 100_000
    max_wall_seconds: float = 600.0
    max_retries_total: int = 10
    max_tool_calls: int = 50


@dataclass
class ContractSpec:
    """Declarative domain invariant / pre-post contract attached to a step."""
    domain: str  # "generic", "aidd", "dental3d"
    rule: str    # e.g. "valid_smiles", "rfd4_contig", "tooth_no_collision", "ortho_step_bounds"
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StepSpec:
    """Single node in the scientific workflow DAG."""
    step_id: str
    agent: str
    tool: str
    domain: str = "generic"
    inputs: Dict[str, Any] = field(default_factory=dict)
    input_types: Dict[str, str] = field(default_factory=dict)
    output_type: str = "Any"
    depends_on: List[str] = field(default_factory=list)
    contracts: List[ContractSpec] = field(default_factory=list)
    estimated_cost_usd: float = 0.01
    estimated_tokens: int = 500
    estimated_latency_s: float = 1.0
    max_retries: int = 1
    priority: int = 0
    pure: bool = True  # Pure/deterministic scientific tools are eligible for L1/L2 caching
    cache_key_fields: List[str] = field(default_factory=list)
    prompt_prefix: str = ""
    allowed_tools: Optional[List[str]] = None


@dataclass
class WorkflowIR:
    """Compiled Intermediate Representation of a SciAgentDSL workflow."""
    name: str
    domain: str  # "aidd", "dental3d", "hybrid", "generic"
    version: str = "2.0"
    budget: BudgetSpec = field(default_factory=BudgetSpec)
    steps: Dict[str, StepSpec] = field(default_factory=dict)
    allowed_tools: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def edges(self) -> List[Tuple[str, str]]:
        result: List[Tuple[str, str]] = []
        for sid, step in self.steps.items():
            for dep in step.depends_on:
                result.append((dep, sid))
        return result
