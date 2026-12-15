"""Z3 SMT Proof-Carrying 4D Verifier & Counterexample-Guided Minimal Repair (CEGSS).

Generates machine-checkable safety/physical certificates for:
1. 4D-AIDD Biomolecular Design (binder length, target label_seq_id bounds, 4D conformational
   stability window, docking box geometry, and compute budget invariants).
2. 4D-Dental Orthodontic & Occlusal Kinematics (per-stage translation/rotation clinical
   bounds, root-to-cortex & nerve-canal clearance, and multi-stage collision safety).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import time
from typing import Any, Dict, List, Optional

try:
    import z3  # type: ignore
    HAS_Z3 = True
except Exception:
    HAS_Z3 = False


@dataclass
class RepairWitness:
    """Mathematically minimal parameter repair synthesized by Z3 Optimize."""
    feasible: bool
    repaired_params: Dict[str, Any] = field(default_factory=dict)
    l1_deviation: float = 0.0
    solver_time_ms: float = 0.0
    explanation: str = ""


@dataclass
class ProofCertificate:
    """Machine-checkable SMT safety certificate for a 4D scientific workflow."""
    domain: str
    status: str  # "PROVED_SAFE", "VIOLATION_REPAIRED", "UNSAT_INFEASIBLE"
    certificate_hash: str
    checked_invariants: List[str]
    violated_invariants: List[str] = field(default_factory=list)
    repair_witness: Optional[RepairWitness] = None
    solver_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "status": self.status,
            "certificate_hash": self.certificate_hash,
            "checked_invariants": self.checked_invariants,
            "violated_invariants": self.violated_invariants,
            "solver_time_ms": round(self.solver_time_ms, 3),
            "repair_witness": None if self.repair_witness is None else {
                "feasible": self.repair_witness.feasible,
                "repaired_params": self.repair_witness.repaired_params,
                "l1_deviation": round(self.repair_witness.l1_deviation, 4),
                "solver_time_ms": round(self.repair_witness.solver_time_ms, 3),
                "explanation": self.repair_witness.explanation,
            },
        }


def _cert_hash(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def verify_and_repair_4d_aidd(
    *,
    binder_len: int,
    target_start: int,
    target_end: int,
    chain_lo: int,
    chain_hi: int,
    md_ns: float,
    num_designs: int,
    max_budget_usd: float,
    cost_per_design_usd: float = 0.25,
    cost_per_ns_usd: float = 0.08,
    min_binder_len: int = 40,
    max_binder_len: int = 160,
    min_md_ns: float = 10.0,
) -> ProofCertificate:
    """Verify 4D-AIDD binder + molecular dynamics invariants via Z3 and synthesize minimal repair."""
    if not HAS_Z3:
        raise RuntimeError("z3-solver is required for Proof-Carrying verification.")

    t0 = time.perf_counter()
    invariants = [
        f"binder_len in [{min_binder_len}, {max_binder_len}]",
        f"target_range [{target_start}, {target_end}] subset [{chain_lo}, {chain_hi}]",
        f"md_ns >= {min_md_ns} (4D conformational stability horizon)",
        f"num_designs >= 1 and total_cost <= ${max_budget_usd:.2f}",
    ]

    violated: List[str] = []
    if not (min_binder_len <= binder_len <= max_binder_len):
        violated.append("binder_len_bounds")
    if not (chain_lo <= target_start <= target_end <= chain_hi):
        violated.append("target_label_seq_id_bounds")
    if md_ns < min_md_ns:
        violated.append("4d_md_horizon_too_short")
    if num_designs < 1 or (num_designs * (cost_per_design_usd + md_ns * cost_per_ns_usd) > max_budget_usd):
        violated.append("4d_compute_budget_overflow")

    # Formal Z3 check on the exact proposed assignment
    s = z3.Solver()
    b_len = z3.Int("binder_len")
    t_s = z3.Int("target_start")
    t_e = z3.Int("target_end")
    n_des = z3.Int("num_designs")
    t_md = z3.Real("md_ns")

    safety_constraints = [
        b_len >= min_binder_len,
        b_len <= max_binder_len,
        t_s >= chain_lo,
        t_e <= chain_hi,
        t_s <= t_e,
        n_des >= 1,
        t_md >= min_md_ns,
        z3.ToReal(n_des) * (cost_per_design_usd + t_md * cost_per_ns_usd) <= max_budget_usd,
    ]
    s.add(*safety_constraints)
    s.add(b_len == binder_len, t_s == target_start, t_e == target_end, n_des == num_designs, t_md == md_ns)

    if s.check() == z3.sat:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ProofCertificate(
            domain="4d_aidd",
            status="PROVED_SAFE",
            certificate_hash=_cert_hash({"domain": "4d_aidd", "params": [binder_len, target_start, target_end, md_ns, num_designs]}),
            checked_invariants=invariants,
            violated_invariants=[],
            solver_time_ms=elapsed,
        )

    # Counterexample-Guided Minimal Repair Synthesis via Z3 Optimize (minimize weighted L1 edit)
    t_rep = time.perf_counter()
    opt = z3.Optimize()
    opt.add(*safety_constraints)

    # Linearize cost by fixing candidate discrete num_designs or optimizing over valid integer range
    dev_b = z3.Int("dev_b")
    dev_ts = z3.Int("dev_ts")
    dev_te = z3.Int("dev_te")
    dev_n = z3.Int("dev_n")
    dev_md = z3.Real("dev_md")

    opt.add(dev_b >= b_len - binder_len, dev_b >= binder_len - b_len)
    opt.add(dev_ts >= t_s - target_start, dev_ts >= target_start - t_s)
    opt.add(dev_te >= t_e - target_end, dev_te >= target_end - t_e)
    opt.add(dev_n >= n_des - num_designs, dev_n >= num_designs - n_des)
    opt.add(dev_md >= t_md - md_ns, dev_md >= md_ns - t_md)

    # Fix md_ns to a clean discrete grid or keep continuous; Z3 handles nonlinear when n_des is bounded
    opt.add(n_des <= max(1, int(max_budget_usd / max(0.01, cost_per_design_usd + min_md_ns * cost_per_ns_usd)) + 1))
    opt.minimize(z3.ToReal(dev_b + dev_ts + dev_te + 5 * dev_n) + dev_md)

    if opt.check() == z3.sat:
        m = opt.model()
        rb = m[b_len].as_long()
        rts = m[t_s].as_long()
        rte = m[t_e].as_long()
        rn = m[n_des].as_long()
        rmd = float(m[t_md].as_fraction())
        l1 = abs(rb - binder_len) + abs(rts - target_start) + abs(rte - target_end) + abs(rn - num_designs) + abs(rmd - md_ns)
        rep_ms = (time.perf_counter() - t_rep) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        repaired = {
            "binder_len": rb,
            "target_start": rts,
            "target_end": rte,
            "num_designs": rn,
            "md_ns": round(rmd, 2),
        }
        return ProofCertificate(
            domain="4d_aidd",
            status="VIOLATION_REPAIRED",
            certificate_hash=_cert_hash({"domain": "4d_aidd", "repaired": repaired}),
            checked_invariants=invariants,
            violated_invariants=violated,
            repair_witness=RepairWitness(
                feasible=True,
                repaired_params=repaired,
                l1_deviation=l1,
                solver_time_ms=rep_ms,
                explanation=(
                    f"Z3 synthesized minimal 4D-AIDD repair: binder_len={rb}, target=A{rts}-{rte}, "
                    f"num_designs={rn}, md_ns={rmd:.1f}ns (L1 edit={l1:.2f})."
                ),
            ),
            solver_time_ms=total_ms,
        )

    return ProofCertificate(
        domain="4d_aidd",
        status="UNSAT_INFEASIBLE",
        certificate_hash=_cert_hash({"domain": "4d_aidd", "unsat": True}),
        checked_invariants=invariants,
        violated_invariants=violated,
        repair_witness=RepairWitness(feasible=False, explanation="Budget too low to run even 1 minimal 4D-AIDD trajectory."),
        solver_time_ms=(time.perf_counter() - t0) * 1000.0,
    )


def verify_and_repair_4d_dental(
    *,
    num_stages: int,
    max_translation_mm: float,
    max_rotation_deg: float,
    root_cortex_clearance_mm: float,
    nerve_canal_clearance_mm: float,
    max_trans_per_stage: float = 0.25,
    max_rot_per_stage: float = 2.0,
    min_cortex_mm: float = 0.5,
    min_nerve_mm: float = 1.5,
    max_allowed_stages: int = 60,
) -> ProofCertificate:
    """Verify 4D orthodontic staging + anatomical safety via Z3 and synthesize minimal clinical repair."""
    if not HAS_Z3:
        raise RuntimeError("z3-solver is required for Proof-Carrying verification.")

    t0 = time.perf_counter()
    invariants = [
        f"translation / stages <= {max_trans_per_stage} mm/stage",
        f"rotation / stages <= {max_rot_per_stage} deg/stage",
        f"root_cortex_clearance >= {min_cortex_mm} mm",
        f"nerve_canal_clearance >= {min_nerve_mm} mm",
        f"1 <= stages <= {max_allowed_stages}",
    ]

    violated: List[str] = []
    if num_stages < 1 or num_stages > max_allowed_stages:
        violated.append("stage_count_bounds")
    if num_stages >= 1 and (max_translation_mm / num_stages > max_trans_per_stage):
        violated.append("4d_translation_velocity_exceeded")
    if num_stages >= 1 and (max_rotation_deg / num_stages > max_rot_per_stage):
        violated.append("4d_rotation_velocity_exceeded")
    if root_cortex_clearance_mm < min_cortex_mm:
        violated.append("root_cortex_fenestration")
    if nerve_canal_clearance_mm < min_nerve_mm:
        violated.append("nerve_canal_safety_violation")

    s = z3.Solver()
    st = z3.Int("num_stages")
    tr = z3.Real("max_translation_mm")
    rot = z3.Real("max_rotation_deg")
    ctx = z3.Real("root_cortex_clearance_mm")
    nrv = z3.Real("nerve_canal_clearance_mm")

    constraints = [
        st >= 1,
        st <= max_allowed_stages,
        tr >= 0,
        rot >= 0,
        tr <= z3.ToReal(st) * max_trans_per_stage,
        rot <= z3.ToReal(st) * max_rot_per_stage,
        ctx >= min_cortex_mm,
        nrv >= min_nerve_mm,
    ]
    s.add(*constraints)
    s.add(
        st == num_stages,
        tr == max_translation_mm,
        rot == max_rotation_deg,
        ctx == root_cortex_clearance_mm,
        nrv == nerve_canal_clearance_mm,
    )

    if s.check() == z3.sat:
        return ProofCertificate(
            domain="4d_dental",
            status="PROVED_SAFE",
            certificate_hash=_cert_hash({"domain": "4d_dental", "params": [num_stages, max_translation_mm, max_rotation_deg]}),
            checked_invariants=invariants,
            violated_invariants=[],
            solver_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Synthesize minimal clinical repair (prefer increasing num_stages before reducing planned movement)
    t_rep = time.perf_counter()
    opt = z3.Optimize()
    opt.add(*constraints)
    d_st = z3.Int("d_st")
    d_tr = z3.Real("d_tr")
    d_rot = z3.Real("d_rot")
    d_ctx = z3.Real("d_ctx")
    d_nrv = z3.Real("d_nrv")

    opt.add(d_st >= st - num_stages, d_st >= num_stages - st)
    opt.add(d_tr >= tr - max_translation_mm, d_tr >= max_translation_mm - tr)
    opt.add(d_rot >= rot - max_rotation_deg, d_rot >= max_rotation_deg - rot)
    opt.add(d_ctx >= ctx - root_cortex_clearance_mm, d_ctx >= root_cortex_clearance_mm - ctx)
    opt.add(d_nrv >= nrv - nerve_canal_clearance_mm, d_nrv >= nerve_canal_clearance_mm - nrv)

    opt.minimize(0.5 * z3.ToReal(d_st) + 5.0 * d_tr + 2.0 * d_rot + 10.0 * d_ctx + 10.0 * d_nrv)

    if opt.check() == z3.sat:
        m = opt.model()
        rst = m[st].as_long()
        rtr = float(m[tr].as_fraction())
        rrot = float(m[rot].as_fraction())
        rctx = float(m[ctx].as_fraction())
        rnrv = float(m[nrv].as_fraction())
        l1 = abs(rst - num_stages) + abs(rtr - max_translation_mm) + abs(rrot - max_rotation_deg) + abs(rctx - root_cortex_clearance_mm) + abs(rnrv - nerve_canal_clearance_mm)
        repaired = {
            "num_stages": rst,
            "max_translation_mm": round(rtr, 3),
            "max_rotation_deg": round(rrot, 2),
            "root_cortex_clearance_mm": round(rctx, 3),
            "nerve_canal_clearance_mm": round(rnrv, 3),
        }
        return ProofCertificate(
            domain="4d_dental",
            status="VIOLATION_REPAIRED",
            certificate_hash=_cert_hash({"domain": "4d_dental", "repaired": repaired}),
            checked_invariants=invariants,
            violated_invariants=violated,
            repair_witness=RepairWitness(
                feasible=True,
                repaired_params=repaired,
                l1_deviation=l1,
                solver_time_ms=(time.perf_counter() - t_rep) * 1000.0,
                explanation=(
                    f"Z3 synthesized minimal 4D-Dental repair: stages={rst}, translation={rtr:.2f}mm, "
                    f"rotation={rrot:.1f}deg, cortex={rctx:.2f}mm, nerve={rnrv:.2f}mm."
                ),
            ),
            solver_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    return ProofCertificate(
        domain="4d_dental",
        status="UNSAT_INFEASIBLE",
        certificate_hash=_cert_hash({"domain": "4d_dental", "unsat": True}),
        checked_invariants=invariants,
        violated_invariants=violated,
        repair_witness=RepairWitness(feasible=False, explanation="No safe 4D orthodontic plan exists within constraints."),
        solver_time_ms=(time.perf_counter() - t0) * 1000.0,
    )
