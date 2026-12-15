# ProofSci4D

**Proof-Carrying 4D Scientific Agency: Counterexample-Guided Synthesis and Epistemic Compute Allocation for Autonomous AIDD and 4D Dental Workflows**

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`ProofSci4D` (package `sci_agent_dsl`) is a verifiable declarative DSL, Z3 SMT proof-carrying verification kernel, and epistemic multi-fidelity runtime designed for high-stakes **4D scientific workflows**—specifically **4D AI-Driven Drug & Biomolecular Design (4D-AIDD)** and **4D Orthodontic & Occlusal Planning (4D-Dental)**.

Unlike unconstrained LLM agent wrappers (ReAct, LangGraph, AutoGen) or purely neural latent world models, `ProofSci4D` couples:
1. **Declarative Scientific DSL & 5-Pass Static Verifier** (`sci_agent_dsl/verifier.py`): Checks DAG acyclicity, typed `$step` dataflow schemas, tool capability whitelists, worst-case cost/token/latency budgets, and domain invariants (RFD4 Contig & `label_seq_id` bounds, RDKit SMILES chemistry, Vina docking boxes, FDI numbering, 3D Trimesh inter-tooth collision, 4D orthodontic staging kinematics, and root-cortex/nerve-canal clearance).
2. **Z3 SMT Proof-Carrying 4D Certificates & Minimal Repair Synthesis (CEGSS)** (`sci_agent_dsl/prover/z3_repair.py`): Generates machine-checkable safety certificates and computes L1-minimal parameter repairs when 4D physical/clinical/budget invariants are violated.
3. **ATSLP v2 + HCMPL v2 + Epistemic VoI/$ Runtime** (`sci_agent_dsl/runtime/`): Combines critical-path DAG scheduling, two-tier content-addressed/prefix caching, and Bayesian multi-fidelity Value-of-Information per Dollar ($\Delta\text{VoI}/\$$) allocation between cheap 3D screening and expensive 4D confirmation.

---

## Verified Local Results (Apple Silicon CPU, Zero GPU Cluster Required)

| Benchmark | Key Metric | Baseline | **ProofSci4D (Ours)** |
| :--- | :--- | :--- | :--- |
| **RQ1: 240-Case Fault Interception** (6 fault classes, real RDKit) | Precision / Recall / F1 | 0.00 / 0.00 (Unconstrained) | **1.0000 / 1.0000 / 1.0000** (`0.099 ms/wf`) |
| **RQ2: 30-Round Real RDKit + Trimesh Campaign** | Cost / Tokens / Fault Leaks | \$7.20 / 80,250 / 6 leaks | **\$2.08 (-71.2%) / 22,744 (-71.7%) / 0 leaks** |
| **RQ3: Wide Heterogeneous DAG** (12 fast + 3 heavy chains) | Makespan (2w / 4w) | 203.8 ms / 106.2 ms (FIFO) | **163.2 ms (-19.9%) / 91.2 ms (-14.1%)** |
| **RQ4a: Z3 4D CEGSS Repair** (100 faulty 4D-AIDD + 4D-Dental) | Proved/Repaired Rate & Latency | Manual retry | **100.0%** (`4.08 ms` AIDD / `29.10 ms` Dental) |
| **RQ4b: Large-Pool 4D Discovery** (`N=300`, \$8 budget, 30 trials) | Best 4D Quality (Regret) | 0.5355 (0.4178) Uniform 4D;<br>0.0000 (0.9533) Greedy 3D→4D | **0.9495 (0.0037 regret, -99.1%)** |
| **RQ4c: Real MoleculeNet BACE-1 Wet-Lab `pIC50`** (`N=250`, 25 trials) | Best `pIC50` (Wilcoxon $p$) | 8.382 Uniform 4D;<br>0.000 Greedy 3D→4D | **8.638** ($p=0.017$ vs Uniform, $p=2.98\times 10^{-8}$ vs Greedy) |
| **RQ5: Real Frontier LLMs** (`gpt-6.1-sol`, `claude-sonnet-5-5`, `gemini-4-neon`) | Verified 4D Safety Compliance | 59.3% Zero-Shot;<br>69.5% Blind Retry (+14,937 tok) | **100.0%** (`5.56–23.42 ms`, 0 extra tokens) |

---

## Quick Reproduction

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
.venv/bin/pip install -e ".[science]" z3-solver

# 2. Run all tests, benchmarks, and generate vector PDF/PNG figures
bash scripts/reproduce_all.sh
```

## Repository Structure

```text
├── sci_agent_dsl/
│   ├── ast_nodes.py             # Typed WorkflowIR, StepSpec, ContractSpec, BudgetSpec
│   ├── parser.py                # Declarative YAML/DSL parser
│   ├── verifier.py              # 5-pass static verifier
│   ├── domains/
│   │   ├── aidd.py              # RFD4 Contig/YAML, RDKit SMILES, Vina box, AMP rules
│   │   └── dental3d.py          # FDI, 3D inter-tooth collision, 4D ortho kinematics, cortex/nerve
│   ├── prover/
│   │   └── z3_repair.py         # Z3 SMT Proof-Carrying 4D Certificates & Minimal Repair (CEGSS)
│   ├── runtime/
│   │   ├── cache.py             # HCMPL v2 (L1 SHA-256 + L2 prefix-aware LRU)
│   │   ├── scheduler.py         # ATSLP v2 critical-path + cache-affinity DAG scheduler
│   │   ├── engine.py            # Parallel execution engine with budget guards
│   │   └── epistemic.py         # Bayesian Multi-Fidelity VoI/$ 4D allocator
│   ├── tools/
│   │   └── real_science.py      # Real RDKit (ETKDG/MMFF94/QED) & Trimesh 3D crown mesh executors
│   └── benchmarks/              # Reproducible RQ1-RQ4 benchmarks & Matplotlib figure scripts
├── tests/test_core.py           # Unit tests
├── results/                     # JSON outputs & publication vector PDF/PNG figures
└── paper/                       # Springer Nature LaTeX manuscript draft & BibTeX
```
