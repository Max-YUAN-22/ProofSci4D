"""AIDD scientific domain verifier plugin (RFD4 Contig, YAML constraints, SMILES, Vina, AMP)."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

from sci_agent_dsl.ast_nodes import (
    ContractSpec,
    Diagnostic,
    FaultCategory,
    Severity,
    StepSpec,
    WorkflowIR,
)
from sci_agent_dsl.domains.base import DomainVerifierPlugin

try:
    from rdkit import Chem  # type: ignore
    _HAS_RDKIT = True
except Exception:
    _HAS_RDKIT = False

_STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
_CONTIG_RANGE_RE = re.compile(r"^([A-Za-z])(\d+)-(\d+)$")
_CONTIG_LEN_RE = re.compile(r"^(\d+)(?:-(\d+))?$")
_SEL_CHAIN_RE = re.compile(r"sel\(\s*['\"]([A-Za-z0-9]+)['\"]\s*\)")

# Valid organic/common SMILES tokens for zero-dependency static validation
_SMILES_ALLOWED_RE = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#$:/\\.%]+$")
_INVALID_ELEMENT_TOKENS = ("Xx", "Zz", "Q", "J", "G")


class AIDDVerifierPlugin(DomainVerifierPlugin):
    """Static domain-invariant verifier for Biomolecular / AIDD workflows."""

    domain_name = "aidd"

    def verify_contract(
        self,
        workflow: WorkflowIR,
        step: StepSpec,
        contract: ContractSpec,
    ) -> List[Diagnostic]:
        rule = contract.rule
        if rule == "rfd4_contig":
            return self._verify_rfd4_contig(step, contract.params)
        if rule == "rfd4_yaml_constraints":
            return self._verify_rfd4_yaml_constraints(step, contract.params)
        if rule == "valid_smiles":
            return self._verify_smiles(step, contract.params)
        if rule == "docking_box_bounds":
            return self._verify_docking_box(step, contract.params)
        if rule == "peptide_constraints":
            return self._verify_peptide(step, contract.params)
        return [
            Diagnostic(
                code="AIDD_UNKNOWN_RULE",
                category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                severity=Severity.WARNING,
                step_id=step.step_id,
                message=f"Unknown AIDD contract rule '{rule}'.",
            )
        ]

    def _verify_rfd4_contig(self, step: StepSpec, params: Dict[str, Any]) -> List[Diagnostic]:
        diags: List[Diagnostic] = []
        contig = str(step.inputs.get("contig", params.get("contig", ""))).strip()
        if not contig:
            return [
                Diagnostic(
                    code="AIDD_EMPTY_CONTIG",
                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message="RFD4 contig specification is empty.",
                )
            ]

        chain_bounds: Dict[str, List[int]] = params.get("chain_bounds", {})
        min_binder_len = int(params.get("min_binder_len", 20))
        max_binder_len = int(params.get("max_binder_len", 400))

        tokens = [t.strip() for t in contig.split(",") if t.strip()]
        has_chain_break = False
        has_target_segment = False

        for tok in tokens:
            if tok == "/0":
                has_chain_break = True
                continue

            m_chain = _CONTIG_RANGE_RE.match(tok)
            if m_chain:
                has_target_segment = True
                chain_id, s_str, e_str = m_chain.group(1), m_chain.group(2), m_chain.group(3)
                start_res, end_res = int(s_str), int(e_str)
                if start_res <= 0 or end_res < start_res:
                    diags.append(
                        Diagnostic(
                            code="AIDD_CONTIG_RANGE_INVALID",
                            category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                            severity=Severity.ERROR,
                            step_id=step.step_id,
                            message=f"Invalid residue range '{tok}': start={start_res}, end={end_res}.",
                        )
                    )
                if chain_bounds:
                    if chain_id not in chain_bounds:
                        diags.append(
                            Diagnostic(
                                code="AIDD_CONTIG_CHAIN_MISSING",
                                category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                                severity=Severity.ERROR,
                                step_id=step.step_id,
                                message=f"Chain '{chain_id}' in '{tok}' not found in target structure chains {list(chain_bounds.keys())}.",
                            )
                        )
                    else:
                        lo, hi = chain_bounds[chain_id]
                        if start_res < lo or end_res > hi:
                            diags.append(
                                Diagnostic(
                                    code="AIDD_CONTIG_RESIDUE_OOB",
                                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                                    severity=Severity.ERROR,
                                    step_id=step.step_id,
                                    message=f"Residue range '{tok}' exceeds target chain {chain_id} label_seq_id bounds [{lo}, {hi}].",
                                )
                            )
                continue

            m_len = _CONTIG_LEN_RE.match(tok)
            if m_len:
                lo_len = int(m_len.group(1))
                hi_len = int(m_len.group(2)) if m_len.group(2) else lo_len
                if lo_len <= 0 or hi_len < lo_len or lo_len < min_binder_len or hi_len > max_binder_len:
                    diags.append(
                        Diagnostic(
                            code="AIDD_BINDER_LENGTH_OOB",
                            category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                            severity=Severity.ERROR,
                            step_id=step.step_id,
                            message=f"Binder length '{tok}' violates allowed bounds [{min_binder_len}, {max_binder_len}].",
                        )
                    )
                continue

            diags.append(
                Diagnostic(
                    code="AIDD_CONTIG_SYNTAX_ERROR",
                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message=f"Unrecognized contig token '{tok}' in '{contig}'.",
                )
            )

        if params.get("require_chain_break", True) and has_target_segment and not has_chain_break:
            diags.append(
                Diagnostic(
                    code="AIDD_MISSING_CHAIN_BREAK",
                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message="Binder design contig specifies target chain without '/0' chain break.",
                )
            )
        return diags

    def _verify_rfd4_yaml_constraints(self, step: StepSpec, params: Dict[str, Any]) -> List[Diagnostic]:
        diags: List[Diagnostic] = []
        raw_yaml = str(step.inputs.get("structure_constraints_yaml", params.get("yaml", "")))
        valid_chains = set(params.get("valid_chains", []))
        if not raw_yaml.strip():
            return diags
        referenced = _SEL_CHAIN_RE.findall(raw_yaml)
        if valid_chains:
            for ch in referenced:
                if ch not in valid_chains:
                    diags.append(
                        Diagnostic(
                            code="AIDD_SELECTOR_CHAIN_OOB",
                            category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                            severity=Severity.ERROR,
                            step_id=step.step_id,
                            message=f"Constraint selector sel('{ch}') references non-existent chain (valid: {sorted(valid_chains)}).",
                        )
                    )
        return diags

    def _verify_smiles(self, step: StepSpec, params: Dict[str, Any]) -> List[Diagnostic]:
        smiles = step.inputs.get("smiles", params.get("smiles"))
        if not isinstance(smiles, str) or not smiles.strip():
            return [
                Diagnostic(
                    code="AIDD_EMPTY_SMILES",
                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message="SMILES input is missing or empty.",
                )
            ]
        smiles = smiles.strip()
        if not self._is_valid_smiles(smiles):
            return [
                Diagnostic(
                    code="AIDD_INVALID_SMILES",
                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message=f"Invalid SMILES string detected statically: '{smiles}'.",
                )
            ]
        return []

    @staticmethod
    def _is_valid_smiles(smiles: str) -> bool:
        if _HAS_RDKIT:
            return Chem.MolFromSmiles(smiles) is not None
        if not _SMILES_ALLOWED_RE.match(smiles):
            return False
        for bad in _INVALID_ELEMENT_TOKENS:
            if bad in smiles:
                return False
        # Check balanced parentheses and brackets
        paren = 0
        bracket = 0
        for ch in smiles:
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren -= 1
                if paren < 0:
                    return False
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket -= 1
                if bracket < 0:
                    return False
        if paren != 0 or bracket != 0:
            return False
        # Check ring closure digits parity outside brackets
        in_bracket = False
        ring_counts: Dict[str, int] = {}
        for ch in smiles:
            if ch == "[":
                in_bracket = True
            elif ch == "]":
                in_bracket = False
            elif not in_bracket and ch.isdigit():
                ring_counts[ch] = ring_counts.get(ch, 0) + 1
        if any(cnt % 2 != 0 for cnt in ring_counts.values()):
            return False
        # Detect obvious valence errors like C(C)(C)(C)(C)C (5-valent carbon)
        if "C(C)(C)(C)(C)" in smiles or "=====" in smiles or "==" in smiles:
            return False
        return any(c in smiles for c in "CNOPSFIcno")

    def _verify_docking_box(self, step: StepSpec, params: Dict[str, Any]) -> List[Diagnostic]:
        diags: List[Diagnostic] = []
        box = step.inputs.get("docking_box", params.get("docking_box", {}))
        if not isinstance(box, dict):
            return [
                Diagnostic(
                    code="AIDD_DOCKING_BOX_INVALID",
                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message="Docking box must be a dict with 'center' and 'size'.",
                )
            ]
        center = box.get("center", [])
        size = box.get("size", [])
        if len(center) != 3 or len(size) != 3:
            return [
                Diagnostic(
                    code="AIDD_DOCKING_BOX_DIM",
                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message="Docking box 'center' and 'size' must each have 3 coordinates.",
                )
            ]
        if any(not math.isfinite(float(v)) for v in list(center) + list(size)):
            diags.append(
                Diagnostic(
                    code="AIDD_DOCKING_BOX_NONFINITE",
                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message="Docking box contains NaN or Inf coordinates.",
                )
            )
            return diags
        min_dim = float(params.get("min_size_angstrom", 5.0))
        max_dim = float(params.get("max_size_angstrom", 60.0))
        for axis, s in zip(("x", "y", "z"), size):
            sf = float(s)
            if sf < min_dim or sf > max_dim:
                diags.append(
                    Diagnostic(
                        code="AIDD_DOCKING_BOX_SIZE_OOB",
                        category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                        severity=Severity.ERROR,
                        step_id=step.step_id,
                        message=f"Docking box size_{axis}={sf} Å outside [{min_dim}, {max_dim}] Å.",
                    )
                )
        return diags

    def _verify_peptide(self, step: StepSpec, params: Dict[str, Any]) -> List[Diagnostic]:
        seq = str(step.inputs.get("sequence", params.get("sequence", ""))).strip().upper()
        min_len = int(params.get("min_len", 8))
        max_len = int(params.get("max_len", 150))
        diags: List[Diagnostic] = []
        if not seq:
            return [
                Diagnostic(
                    code="AIDD_EMPTY_PEPTIDE",
                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message="Peptide sequence is empty.",
                )
            ]
        bad_aa = sorted(set(seq) - _STANDARD_AA)
        if bad_aa:
            diags.append(
                Diagnostic(
                    code="AIDD_NONSTANDARD_AA",
                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message=f"Peptide sequence contains non-standard amino acids: {bad_aa}.",
                )
            )
        if len(seq) < min_len or len(seq) > max_len:
            diags.append(
                Diagnostic(
                    code="AIDD_PEPTIDE_LEN_OOB",
                    category=FaultCategory.AIDD_CHEMISTRY_OR_CONTIG,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message=f"Peptide length {len(seq)} outside allowed bounds [{min_len}, {max_len}].",
                )
            )
        return diags
