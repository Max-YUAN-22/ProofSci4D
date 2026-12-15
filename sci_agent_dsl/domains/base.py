"""Base plugin interface for domain-specific scientific contract verification."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from sci_agent_dsl.ast_nodes import ContractSpec, Diagnostic, StepSpec, WorkflowIR


class DomainVerifierPlugin(ABC):
    """Abstract interface implemented by each scientific domain plugin."""

    domain_name: str = "generic"

    @abstractmethod
    def verify_contract(
        self,
        workflow: WorkflowIR,
        step: StepSpec,
        contract: ContractSpec,
    ) -> List[Diagnostic]:
        """Verify a single contract attached to a step statically."""
        raise NotImplementedError
