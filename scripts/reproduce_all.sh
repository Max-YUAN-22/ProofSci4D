#!/usr/bin/env bash
set -euo pipefail

PY="${1:-.venv/bin/python}"

echo "[1/3] Running unit tests..."
"$PY" -m unittest discover -s tests -v

echo "[2/3] Running RQ1-RQ3 real RDKit + Trimesh + Wide-DAG evaluation..."
"$PY" -m sci_agent_dsl.benchmarks.run_eval

echo "[3/3] Running 2027 4D Z3 CEGSS + Epistemic VoI/$ evaluation..."
"$PY" -m sci_agent_dsl.benchmarks.bench_2027_4d

echo "All experiments and figures reproduced under results/."
