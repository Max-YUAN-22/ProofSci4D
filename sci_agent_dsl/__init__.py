"""SciAgentDSL v2: Verifiable Declarative Agent DSL for Scientific Workflows."""

from sci_agent_dsl.ast_nodes import (
    BudgetSpec,
    ContractSpec,
    Diagnostic,
    Severity,
    StepSpec,
    WorkflowIR,
)
from sci_agent_dsl.parser import parse_workflow
from sci_agent_dsl.verifier import StaticVerifier, VerificationReport

__all__ = [
    "BudgetSpec",
    "ContractSpec",
    "Diagnostic",
    "Severity",
    "StepSpec",
    "WorkflowIR",
    "parse_workflow",
    "StaticVerifier",
    "VerificationReport",
]
__version__ = "2.0.0"
