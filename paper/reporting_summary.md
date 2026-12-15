# Nature Portfolio Reporting Summary & Artifact Reproducibility Checklist

## 1. Software & Environment
- **Repository:** https://github.com/Max-YUAN-22/ProofSci4D (MIT License)
- **Hardware Used:** Single Apple Silicon MacBook Pro (CPU-only; zero GPU cluster required)
- **Key Versions:** Python 3.9+, `rdkit==2025.9.2`, `trimesh==4.12.2`, `z3-solver==5.5.0.0`, `scipy==1.13.1`, `numpy==2.0.2`, `networkx==3.2.1`, `matplotlib==3.9.4`
- **One-Command Reproduction:** `bash scripts/reproduce_all.sh`

## 2. Public Datasets & Provenance
- **RCSB PDB (10 mmCIFs):** `5O45`, `3DI3`, `1WWW`, `4ZXB`, `6M0J`, `1TUP`, `2VSM`, `3K2M`, `4G0N`, `5C7X` via `scripts/fetch_real_datasets.py`.
- **MoleculeNet Wet-Lab Benchmarks (3,000 real drugs loaded across 3 datasets):**
  - `bace.csv` (BACE-1 human inhibitor experimental `pIC50`)
  - `delaney-processed.csv` (ESOL experimental aqueous solubility `logS`)
  - `Lipophilicity.csv` (AstraZeneca experimental `logD`)

## 3. Statistical Rigor
- **Random Seeds:** All benchmarks use explicit fixed seeds (`seed=42`, trial seeds `100..124`).
- **Statistical Tests:** Paired one-sided Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`), 95% bootstrap confidence intervals (2,000 resamples), Cohen's $d$ paired effect sizes, and exact McNemar binomial tests (`scipy.stats.binomtest`) for live frontier LLM compliance gains.
- **Honest Negative/Boundary Results Reported:** UNSAT infeasible boundary tests (40 cases, 100% honest refusal) and Lipophilicity flat-SAR boundary behavior (`p = 0.957`) are explicitly reported in the manuscript.

## 4. Security & Ethics
- No private patient data, human subjects, or animal experiments were used.
- API credentials for live RQ5 frontier LLM runs were loaded strictly from untracked local `.env` and excluded via `.gitignore`.
