"""3D/4D Dental Mesh & Orthodontic Kinematics domain verifier plugin (Teeth3DS / ToothFairy)."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from sci_agent_dsl.ast_nodes import (
    ContractSpec,
    Diagnostic,
    FaultCategory,
    Severity,
    StepSpec,
    WorkflowIR,
)
from sci_agent_dsl.domains.base import DomainVerifierPlugin

# Valid permanent dentition FDI numbers (4 quadrants x 8 teeth)
_VALID_FDI = (
    set(range(11, 19))
    | set(range(21, 29))
    | set(range(31, 39))
    | set(range(41, 49))
)


class Dental3DVerifierPlugin(DomainVerifierPlugin):
    """Static domain-invariant verifier for 3D/4D Dental Mesh & CBCT planning workflows."""

    domain_name = "dental3d"

    def verify_contract(
        self,
        workflow: WorkflowIR,
        step: StepSpec,
        contract: ContractSpec,
    ) -> List[Diagnostic]:
        rule = contract.rule
        if rule == "valid_fdi_teeth":
            return self._verify_fdi_teeth(step, contract.params)
        if rule == "tooth_no_collision":
            return self._verify_tooth_no_collision(step, contract.params)
        if rule == "ortho_step_kinematics":
            return self._verify_ortho_kinematics(step, contract.params)
        if rule == "root_cortex_clearance":
            return self._verify_root_cortex_clearance(step, contract.params)
        return [
            Diagnostic(
                code="DENTAL_UNKNOWN_RULE",
                category=FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS,
                severity=Severity.WARNING,
                step_id=step.step_id,
                message=f"Unknown Dental3D contract rule '{rule}'.",
            )
        ]

    def _verify_fdi_teeth(self, step: StepSpec, params: Dict[str, Any]) -> List[Diagnostic]:
        fdi_list = step.inputs.get("fdi_teeth", params.get("fdi_teeth", []))
        diags: List[Diagnostic] = []
        if not isinstance(fdi_list, list) or not fdi_list:
            return [
                Diagnostic(
                    code="DENTAL_EMPTY_FDI",
                    category=FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message="FDI tooth list is empty or invalid.",
                )
            ]
        for t in fdi_list:
            try:
                ti = int(t)
            except (TypeError, ValueError):
                ti = -1
            if ti not in _VALID_FDI:
                diags.append(
                    Diagnostic(
                        code="DENTAL_INVALID_FDI",
                        category=FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS,
                        severity=Severity.ERROR,
                        step_id=step.step_id,
                        message=f"Invalid FDI tooth number '{t}' (must be in 11-18, 21-28, 31-38, 41-48).",
                    )
                )
        return diags

    def _verify_tooth_no_collision(self, step: StepSpec, params: Dict[str, Any]) -> List[Diagnostic]:
        """Statically detect inter-tooth penetration using 3D bounding spheres (Teeth3DS meshes)."""
        teeth = step.inputs.get("teeth_poses", params.get("teeth_poses", []))
        max_penetration_mm = float(params.get("max_penetration_mm", 0.05))
        diags: List[Diagnostic] = []
        if not isinstance(teeth, list) or len(teeth) < 2:
            return diags

        for i in range(len(teeth)):
            ti = teeth[i]
            ci = np.asarray(ti.get("center", [0.0, 0.0, 0.0]), dtype=float)
            ri = float(ti.get("radius_mm", 3.5))
            if not np.all(np.isfinite(ci)) or ri <= 0:
                diags.append(
                    Diagnostic(
                        code="DENTAL_INVALID_GEOMETRY",
                        category=FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS,
                        severity=Severity.ERROR,
                        step_id=step.step_id,
                        message=f"Tooth '{ti.get('fdi', i)}' has non-finite center or non-positive radius.",
                    )
                )
                continue
            for j in range(i + 1, len(teeth)):
                tj = teeth[j]
                cj = np.asarray(tj.get("center", [0.0, 0.0, 0.0]), dtype=float)
                rj = float(tj.get("radius_mm", 3.5))
                if not np.all(np.isfinite(cj)) or rj <= 0:
                    continue
                dist = float(np.linalg.norm(ci - cj))
                penetration = (ri + rj) - dist
                if penetration > max_penetration_mm:
                    diags.append(
                        Diagnostic(
                            code="DENTAL_TOOTH_COLLISION",
                            category=FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS,
                            severity=Severity.ERROR,
                            step_id=step.step_id,
                            message=(
                                f"Inter-tooth collision detected between FDI {ti.get('fdi', i)} and "
                                f"FDI {tj.get('fdi', j)}: penetration={penetration:.3f} mm > {max_penetration_mm:.3f} mm."
                            ),
                        )
                    )
        return diags

    def _verify_ortho_kinematics(self, step: StepSpec, params: Dict[str, Any]) -> List[Diagnostic]:
        """Verify 4D orthodontic aligner staging physical bounds (max translation & rotation per stage)."""
        max_trans_mm = float(params.get("max_translation_mm_per_stage", 0.25))
        max_rot_deg = float(params.get("max_rotation_deg_per_stage", 2.0))
        stages = int(step.inputs.get("num_stages", params.get("num_stages", 1)))
        diags: List[Diagnostic] = []
        if stages <= 0:
            return [
                Diagnostic(
                    code="DENTAL_INVALID_STAGES",
                    category=FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message=f"Orthodontic num_stages must be positive, got {stages}.",
                )
            ]

        moves = step.inputs.get("planned_moves", params.get("planned_moves", []))
        for mv in moves:
            fdi = mv.get("fdi", "unknown")
            dx = float(mv.get("translation_mm", 0.0))
            drot = float(mv.get("rotation_deg", 0.0))
            if not (math.isfinite(dx) and math.isfinite(drot)):
                diags.append(
                    Diagnostic(
                        code="DENTAL_NONFINITE_MOVE",
                        category=FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS,
                        severity=Severity.ERROR,
                        step_id=step.step_id,
                        message=f"Tooth FDI {fdi} has non-finite orthodontic motion.",
                    )
                )
                continue
            per_stage_trans = abs(dx) / stages
            per_stage_rot = abs(drot) / stages
            if per_stage_trans > max_trans_mm:
                diags.append(
                    Diagnostic(
                        code="DENTAL_TRANSLATION_OOB",
                        category=FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS,
                        severity=Severity.ERROR,
                        step_id=step.step_id,
                        message=(
                            f"Tooth FDI {fdi} translation {per_stage_trans:.3f} mm/stage "
                            f"exceeds clinical limit {max_trans_mm:.3f} mm/stage."
                        ),
                    )
                )
            if per_stage_rot > max_rot_deg:
                diags.append(
                    Diagnostic(
                        code="DENTAL_ROTATION_OOB",
                        category=FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS,
                        severity=Severity.ERROR,
                        step_id=step.step_id,
                        message=(
                            f"Tooth FDI {fdi} rotation {per_stage_rot:.2f} deg/stage "
                            f"exceeds clinical limit {max_rot_deg:.2f} deg/stage."
                        ),
                    )
                )
        return diags

    def _verify_root_cortex_clearance(self, step: StepSpec, params: Dict[str, Any]) -> List[Diagnostic]:
        """Verify 3D root-to-cortical-bone and inferior alveolar nerve canal clearance (ToothFairy3)."""
        min_cortex_mm = float(params.get("min_cortex_mm", 0.5))
        min_nerve_mm = float(params.get("min_nerve_mm", 1.5))
        diags: List[Diagnostic] = []

        cortex_mm = step.inputs.get("root_cortex_clearance_mm", params.get("root_cortex_clearance_mm"))
        nerve_mm = step.inputs.get("nerve_canal_clearance_mm", params.get("nerve_canal_clearance_mm"))
        if cortex_mm is not None and float(cortex_mm) < min_cortex_mm:
            diags.append(
                Diagnostic(
                    code="DENTAL_CORTEX_FENESTRATION",
                    category=FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message=f"Root-to-cortex clearance {float(cortex_mm):.2f} mm < safety threshold {min_cortex_mm:.2f} mm.",
                )
            )
        if nerve_mm is not None and float(nerve_mm) < min_nerve_mm:
            diags.append(
                Diagnostic(
                    code="DENTAL_NERVE_CANAL_VIOLATION",
                    category=FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS,
                    severity=Severity.ERROR,
                    step_id=step.step_id,
                    message=f"Inferior alveolar nerve canal clearance {float(nerve_mm):.2f} mm < safety threshold {min_nerve_mm:.2f} mm.",
                )
            )
        return diags
