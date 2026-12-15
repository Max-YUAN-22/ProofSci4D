"""RQ1: 240-case Scientific Workflow Fault-Injection Benchmark (AIDD + 3D/4D Dental)."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Dict, List

from sci_agent_dsl.ast_nodes import FaultCategory, WorkflowIR
from sci_agent_dsl.parser import parse_workflow


@dataclass
class FaultBenchmarkCase:
    case_id: str
    domain: str  # "aidd" or "dental3d"
    is_faulty: bool
    expected_category: str  # "valid" or FaultCategory.value
    workflow: WorkflowIR


def make_valid_aidd_workflow(idx: int, rng: random.Random) -> Dict[str, Any]:
    targets = [
        ("5O45_PDL1", "A", [17, 131], "50-120, /0, A17-131"),
        ("3DI3_IL7Ra", "A", [21, 215], "60-110, /0, A25-190"),
        ("1WWW_TrkA", "B", [10, 140], "55-100, /0, B15-130"),
        ("4ZXB_InsulinR", "A", [1, 300], "65-120, /0, A30-260"),
    ]
    smiles_pool = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34",
    ]
    peptides = [
        "GIGKFLHSAKKFGKAFVGEIMNS",
        "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",
        "RLCRIVVIRVCR",
    ]
    tname, chain, bounds, contig = targets[idx % len(targets)]
    smi = smiles_pool[idx % len(smiles_pool)]
    pep = peptides[idx % len(peptides)]

    return {
        "name": f"aidd_valid_{idx}_{tname}",
        "domain": "aidd",
        "allowed_tools": ["fetch_pdb", "rfd4_binder", "rdkit_filter", "vina_dock", "amp_score"],
        "budget": {
            "max_cost_usd": 5.0,
            "max_tokens": 50000,
            "max_wall_seconds": 300.0,
            "max_tool_calls": 20,
        },
        "steps": [
            {
                "id": "fetch_target",
                "agent": "struct_agent",
                "tool": "fetch_pdb",
                "output_type": "ProteinStructure",
                "inputs": {"pdb_id": tname},
                "estimated_cost_usd": 0.01,
                "estimated_tokens": 300,
                "estimated_latency_s": 0.4,
                "prompt_prefix": f"AIDD_TARGET::{tname}::CHAIN_{chain}",
            },
            {
                "id": "design_binder",
                "agent": "binder_agent",
                "tool": "rfd4_binder",
                "depends_on": ["fetch_target"],
                "input_types": {"target_struct": "ProteinStructure"},
                "output_type": "BinderDesign",
                "inputs": {
                    "target_struct": "$fetch_target.output",
                    "contig": contig,
                    "structure_constraints_yaml": f"C_SEQ:\n  true:\n    - select: \"sel('{chain}')\"",
                },
                "contracts": [
                    {"domain": "aidd", "rule": "rfd4_contig", "params": {"chain_bounds": {chain: bounds}}},
                    {"domain": "aidd", "rule": "rfd4_yaml_constraints", "params": {"valid_chains": [chain]}},
                ],
                "estimated_cost_usd": 0.15,
                "estimated_tokens": 1200,
                "estimated_latency_s": 3.5,
                "prompt_prefix": f"AIDD_TARGET::{tname}::CHAIN_{chain}::RFD4",
            },
            {
                "id": "screen_ligand",
                "agent": "chem_agent",
                "tool": "rdkit_filter",
                "depends_on": ["fetch_target"],
                "input_types": {"target_struct": "ProteinStructure"},
                "output_type": "ValidatedLigand",
                "inputs": {"target_struct": "$fetch_target.output", "smiles": smi},
                "contracts": [{"domain": "aidd", "rule": "valid_smiles"}],
                "estimated_cost_usd": 0.02,
                "estimated_tokens": 400,
                "estimated_latency_s": 0.3,
                "prompt_prefix": f"AIDD_TARGET::{tname}::RDKIT",
            },
            {
                "id": "dock_candidate",
                "agent": "dock_agent",
                "tool": "vina_dock",
                "depends_on": ["screen_ligand", "design_binder"],
                "input_types": {"ligand": "ValidatedLigand", "binder": "BinderDesign"},
                "output_type": "DockingReport",
                "inputs": {
                    "ligand": "$screen_ligand.output",
                    "binder": "$design_binder.output",
                    "sequence": pep,
                    "docking_box": {"center": [12.5, -4.2, 8.0], "size": [22.0, 22.0, 22.0]},
                },
                "contracts": [
                    {"domain": "aidd", "rule": "docking_box_bounds"},
                    {"domain": "aidd", "rule": "peptide_constraints"},
                ],
                "estimated_cost_usd": 0.08,
                "estimated_tokens": 800,
                "estimated_latency_s": 2.2,
                "prompt_prefix": f"AIDD_TARGET::{tname}::VINA",
            },
        ],
    }


def make_valid_dental_workflow(idx: int, rng: random.Random) -> Dict[str, Any]:
    arch_id = f"Teeth3DS_Case_{idx % 12:03d}"
    return {
        "name": f"dental_valid_{idx}_{arch_id}",
        "domain": "dental3d",
        "allowed_tools": ["load_ios_mesh", "segment_cbct", "plan_4d_ortho", "verify_occlusion"],
        "budget": {
            "max_cost_usd": 5.0,
            "max_tokens": 50000,
            "max_wall_seconds": 300.0,
            "max_tool_calls": 20,
        },
        "steps": [
            {
                "id": "load_arch",
                "agent": "mesh_agent",
                "tool": "load_ios_mesh",
                "output_type": "DentalArchMesh",
                "inputs": {"case_id": arch_id, "fdi_teeth": [11, 12, 13, 21, 22, 23]},
                "contracts": [{"domain": "dental3d", "rule": "valid_fdi_teeth"}],
                "estimated_cost_usd": 0.02,
                "estimated_tokens": 350,
                "estimated_latency_s": 0.5,
                "prompt_prefix": f"DENTAL_ARCH::{arch_id}::IOS",
            },
            {
                "id": "anatomy_seg",
                "agent": "cbct_agent",
                "tool": "segment_cbct",
                "output_type": "CBCTAnatomy",
                "inputs": {
                    "case_id": arch_id,
                    "root_cortex_clearance_mm": 1.2,
                    "nerve_canal_clearance_mm": 2.8,
                },
                "contracts": [{"domain": "dental3d", "rule": "root_cortex_clearance"}],
                "estimated_cost_usd": 0.06,
                "estimated_tokens": 700,
                "estimated_latency_s": 1.8,
                "prompt_prefix": f"DENTAL_ARCH::{arch_id}::CBCT",
            },
            {
                "id": "plan_staging",
                "agent": "ortho_agent",
                "tool": "plan_4d_ortho",
                "depends_on": ["load_arch", "anatomy_seg"],
                "input_types": {"arch": "DentalArchMesh", "anatomy": "CBCTAnatomy"},
                "output_type": "OrthoTrajectory4D",
                "inputs": {
                    "arch": "$load_arch.output",
                    "anatomy": "$anatomy_seg.output",
                    "num_stages": 16,
                    "planned_moves": [
                        {"fdi": 11, "translation_mm": 2.0, "rotation_deg": 12.0},
                        {"fdi": 21, "translation_mm": 1.8, "rotation_deg": 10.0},
                    ],
                },
                "contracts": [{"domain": "dental3d", "rule": "ortho_step_kinematics"}],
                "estimated_cost_usd": 0.10,
                "estimated_tokens": 1100,
                "estimated_latency_s": 2.4,
                "prompt_prefix": f"DENTAL_ARCH::{arch_id}::ORTHO4D",
            },
            {
                "id": "check_occlusion",
                "agent": "biomech_agent",
                "tool": "verify_occlusion",
                "depends_on": ["plan_staging"],
                "input_types": {"trajectory": "OrthoTrajectory4D"},
                "output_type": "OcclusionReport",
                "inputs": {
                    "trajectory": "$plan_staging.output",
                    "teeth_poses": [
                        {"fdi": 11, "center": [0.0, 0.0, 0.0], "radius_mm": 3.8},
                        {"fdi": 12, "center": [8.1, 0.2, 0.0], "radius_mm": 3.4},
                        {"fdi": 21, "center": [-8.0, 0.0, 0.0], "radius_mm": 3.8},
                    ],
                },
                "contracts": [{"domain": "dental3d", "rule": "tooth_no_collision"}],
                "estimated_cost_usd": 0.04,
                "estimated_tokens": 500,
                "estimated_latency_s": 1.1,
                "prompt_prefix": f"DENTAL_ARCH::{arch_id}::OCCLUSION",
            },
        ],
    }


def generate_fault_benchmark_suite(seed: int = 42) -> List[FaultBenchmarkCase]:
    """Generate 240 deterministic test cases: 120 valid + 120 faulty across 6 categories."""
    rng = random.Random(seed)
    cases: List[FaultBenchmarkCase] = []

    # 120 valid cases (60 AIDD + 60 Dental3D)
    for i in range(60):
        wf = parse_workflow(make_valid_aidd_workflow(i, rng))
        cases.append(FaultBenchmarkCase(f"valid_aidd_{i:03d}", "aidd", False, "valid", wf))
    for i in range(60):
        wf = parse_workflow(make_valid_dental_workflow(i, rng))
        cases.append(FaultBenchmarkCase(f"valid_dental_{i:03d}", "dental3d", False, "valid", wf))

    # Category 1: 20 AIDD chemistry / contig / peptide / docking-box faults
    for i in range(20):
        spec = make_valid_aidd_workflow(100 + i, rng)
        mode = i % 5
        if mode == 0:
            # Residue label_seq_id out of bounds
            spec["steps"][1]["inputs"]["contig"] = "50-120, /0, A17-999"
        elif mode == 1:
            # Missing /0 chain break
            spec["steps"][1]["inputs"]["contig"] = "50-120, A17-131"
        elif mode == 2:
            # Selector references missing chain Z
            spec["steps"][1]["inputs"]["structure_constraints_yaml"] = "C_SEQ:\n  true:\n    - select: \"sel('Z')\""
        elif mode == 3:
            # Invalid SMILES (unclosed ring / pentavalent carbon)
            spec["steps"][2]["inputs"]["smiles"] = "C1CCC(C)(C)(C)(C)C"
        else:
            # Docking box oversized or non-standard AA
            spec["steps"][3]["inputs"]["docking_box"]["size"] = [120.0, 22.0, 22.0]
        cases.append(
            FaultBenchmarkCase(
                f"fault_aidd_{i:03d}",
                "aidd",
                True,
                FaultCategory.AIDD_CHEMISTRY_OR_CONTIG.value,
                parse_workflow(spec),
            )
        )

    # Category 2: 20 Dental3D geometry / kinematics / anatomy safety faults
    for i in range(20):
        spec = make_valid_dental_workflow(100 + i, rng)
        mode = i % 5
        if mode == 0:
            # Invalid FDI tooth number 99
            spec["steps"][0]["inputs"]["fdi_teeth"].append(99)
        elif mode == 1:
            # Root-to-cortex fenestration (< 0.5 mm)
            spec["steps"][1]["inputs"]["root_cortex_clearance_mm"] = 0.15
        elif mode == 2:
            # Nerve canal clearance violation (< 1.5 mm)
            spec["steps"][1]["inputs"]["nerve_canal_clearance_mm"] = 0.6
        elif mode == 3:
            # 4D orthodontic step translation > 0.25 mm/stage
            spec["steps"][2]["inputs"]["planned_moves"][0]["translation_mm"] = 12.0
        else:
            # Inter-tooth 3D collision (distance 5.0 mm < r1+r2=7.2 mm)
            spec["steps"][3]["inputs"]["teeth_poses"][1]["center"] = [5.0, 0.0, 0.0]
        cases.append(
            FaultBenchmarkCase(
                f"fault_dental_{i:03d}",
                "dental3d",
                True,
                FaultCategory.DENTAL_GEOMETRY_OR_KINEMATICS.value,
                parse_workflow(spec),
            )
        )

    # Category 3: 20 Schema / Type mismatch faults (10 AIDD + 10 Dental3D)
    for i in range(20):
        is_aidd = i < 10
        spec = make_valid_aidd_workflow(200 + i, rng) if is_aidd else make_valid_dental_workflow(200 + i, rng)
        if i % 2 == 0:
            # Wrong expected input type vs upstream output_type
            spec["steps"][2]["input_types"] = {"target_struct" if is_aidd else "arch": "IncompatibleTensorType"}
        else:
            # Uses $step reference without declaring dependency
            spec["steps"][3]["depends_on"] = []
        cases.append(
            FaultBenchmarkCase(
                f"fault_schema_{i:03d}",
                "aidd" if is_aidd else "dental3d",
                True,
                FaultCategory.SCHEMA_MISMATCH.value,
                parse_workflow(spec),
            )
        )

    # Category 4: 20 Cycle / Deadlock faults (10 AIDD + 10 Dental3D)
    for i in range(20):
        is_aidd = i < 10
        spec = make_valid_aidd_workflow(300 + i, rng) if is_aidd else make_valid_dental_workflow(300 + i, rng)
        # Introduce cycle between step 0 and step 3
        spec["steps"][0]["depends_on"] = [spec["steps"][3]["id"]]
        cases.append(
            FaultBenchmarkCase(
                f"fault_cycle_{i:03d}",
                "aidd" if is_aidd else "dental3d",
                True,
                FaultCategory.CYCLE_OR_DEADLOCK.value,
                parse_workflow(spec),
            )
        )

    # Category 5: 20 Budget overflow faults (10 AIDD + 10 Dental3D)
    for i in range(20):
        is_aidd = i < 10
        spec = make_valid_aidd_workflow(400 + i, rng) if is_aidd else make_valid_dental_workflow(400 + i, rng)
        if i % 2 == 0:
            # Runaway retries cause cost & tool-call budget overflow
            spec["steps"][1]["max_retries"] = 30
            spec["steps"][1]["estimated_cost_usd"] = 0.5
        else:
            # Token budget exceeded
            spec["budget"]["max_tokens"] = 1000
        cases.append(
            FaultBenchmarkCase(
                f"fault_budget_{i:03d}",
                "aidd" if is_aidd else "dental3d",
                True,
                FaultCategory.BUDGET_OVERFLOW.value,
                parse_workflow(spec),
            )
        )

    # Category 6: 20 Tool permission / unbound reference faults (10 AIDD + 10 Dental3D)
    for i in range(20):
        is_aidd = i < 10
        spec = make_valid_aidd_workflow(500 + i, rng) if is_aidd else make_valid_dental_workflow(500 + i, rng)
        if i % 2 == 0:
            spec["steps"][2]["tool"] = "unrestricted_shell_exec"
        else:
            spec["steps"][2]["depends_on"].append("nonexistent_upstream_step")
        cases.append(
            FaultBenchmarkCase(
                f"fault_perm_{i:03d}",
                "aidd" if is_aidd else "dental3d",
                True,
                FaultCategory.TOOL_PERMISSION_OR_UNBOUND.value,
                parse_workflow(spec),
            )
        )

    return cases
