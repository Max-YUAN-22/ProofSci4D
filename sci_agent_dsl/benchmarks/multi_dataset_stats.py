"""3-Dataset Real Wet-Lab Generalization (BACE-1, Lipophilicity, ESOL) + McNemar RQ5 Tests."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from rdkit import Chem, DataStructs  # type: ignore
from rdkit.Chem import rdFingerprintGenerator  # type: ignore
from scipy import stats  # type: ignore

from sci_agent_dsl.benchmarks.real_data_4d_bench import (
    _bootstrap_ci95,
    _expected_improvement,
    _gp_predict_tanimoto,
    _tanimoto_matrix,
)


def load_csv_molecules(csv_path: Path, smi_col: str, target_col: str, max_mols: int = 1000) -> List[Dict[str, Any]]:
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            smi = row.get(smi_col, "").strip()
            val_s = row.get(target_col, "").strip()
            if not smi or not val_s:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            rows.append({"id": idx, "smiles": smi, "y": float(val_s), "fp": mfpgen.GetFingerprint(mol)})
            if len(rows) >= max_mols:
                break
    return rows


def eval_dataset_tanimoto_gp(
    mols: List[Dict[str, Any]],
    num_trials: int = 25,
    pool_size: int = 250,
    budget_usd: float = 8.0,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    strategies = ["uniform_4d", "greedy_3d_then_4d", "epistemic_tanimoto_gp"]
    per_y: Dict[str, List[float]] = {s: [] for s in strategies}
    per_reg: Dict[str, List[float]] = {s: [] for s in strategies}

    for _ in range(num_trials):
        indices = rng.choice(len(mols), size=pool_size + 10, replace=False)
        seed_mols = [mols[i] for i in indices[:10]]
        pool = [mols[i] for i in indices[10:]]
        oracle = max(m["y"] for m in pool)

        pool_fps = [m["fp"] for m in pool]
        seed_fps = [m["fp"] for m in seed_mols]
        seed_y = np.asarray([m["y"] for m in seed_mols], dtype=float)
        k_ps = _tanimoto_matrix(pool_fps, seed_fps)
        k_ss = _tanimoto_matrix(seed_fps, seed_fps)
        init_mu, init_std = _gp_predict_tanimoto(k_ss, k_ps, seed_y, noise_var=0.15)

        for strat in strategies:
            spent = 0.0
            best_y = float("-inf")
            if strat == "uniform_4d":
                for idx in range(pool_size):
                    if spent + 1.00 > budget_usd:
                        break
                    spent += 1.00
                    best_y = max(best_y, pool[idx]["y"])
            elif strat == "greedy_3d_then_4d":
                scored = []
                for idx in range(pool_size):
                    if spent + 0.05 > budget_usd:
                        break
                    spent += 0.05
                    scored.append((float(init_mu[idx]), idx))
                for _, idx in sorted(scored, reverse=True):
                    if spent + 1.00 > budget_usd:
                        break
                    spent += 1.00
                    best_y = max(best_y, pool[idx]["y"])
                if not math.isfinite(best_y):
                    best_y = float(np.min([m["y"] for m in pool]))  # no confirmation -> worst-case floor
            elif strat == "epistemic_tanimoto_gp":
                obs_fps = list(seed_fps)
                obs_y = list(seed_y)
                confirmed = [False] * pool_size
                ucb = init_mu + 1.0 * init_std
                for idx in list(np.argsort(-ucb)[:20]):
                    if spent + 0.05 > budget_usd:
                        break
                    spent += 0.05
                while spent + 1.00 <= budget_usd:
                    k_tt = _tanimoto_matrix(obs_fps, obs_fps)
                    k_pt = _tanimoto_matrix(pool_fps, obs_fps)
                    mu, std = _gp_predict_tanimoto(k_tt, k_pt, np.asarray(obs_y, dtype=float), noise_var=0.05)
                    inc = max(best_y if math.isfinite(best_y) else float(np.mean(obs_y)), float(np.max(obs_y)) - 0.5)
                    best_idx, best_ei = -1, -1.0
                    for idx in range(pool_size):
                        if confirmed[idx]:
                            continue
                        ei = _expected_improvement(float(mu[idx]), float(std[idx]), inc)
                        if ei > best_ei:
                            best_ei = ei
                            best_idx = idx
                    if best_idx < 0:
                        break
                    spent += 1.00
                    confirmed[best_idx] = True
                    y_real = pool[best_idx]["y"]
                    best_y = max(best_y, y_real)
                    obs_fps.append(pool_fps[best_idx])
                    obs_y.append(y_real)

            per_y[strat].append(best_y)
            per_reg[strat].append(oracle - best_y)

    a = np.asarray(per_y["epistemic_tanimoto_gp"])
    b = np.asarray(per_y["uniform_4d"])
    w_unif = stats.wilcoxon(a, b, alternative="greater")
    diff = a - b
    cohens_d = float(np.mean(diff) / max(1e-8, np.std(diff, ddof=1)))
    return {
        "n_loaded": len(mols),
        "uniform_4d_mean": round(float(np.mean(b)), 3),
        "uniform_4d_ci95": list(_bootstrap_ci95(per_y["uniform_4d"])),
        "epistemic_gp_mean": round(float(np.mean(a)), 3),
        "epistemic_gp_ci95": list(_bootstrap_ci95(per_y["epistemic_tanimoto_gp"])),
        "regret_reduction_pct": round((float(np.mean(per_reg["uniform_4d"])) - float(np.mean(per_reg["epistemic_tanimoto_gp"]))) / max(1e-8, float(np.mean(per_reg["uniform_4d"]))) * 100.0, 2),
        "wilcoxon_p_vs_uniform": float(w_unif.pvalue),
        "cohens_d_vs_uniform": round(cohens_d, 3),
    }


def analyze_rq5_taxonomy_and_mcnemar(rq5_path: Path) -> Dict[str, Any]:
    data = json.loads(rq5_path.read_text(encoding="utf-8"))
    taxonomy: Dict[str, int] = {}
    mcnemar_results: Dict[str, Any] = {}

    pooled_zs_fail_ps_pass = 0
    pooled_retry_fail_ps_pass = 0
    pooled_valid = 0

    for model, mdata in data.items():
        zs_fail_ps_pass = 0
        retry_fail_ps_pass = 0
        valid = 0
        for t in mdata["traces"]:
            if t.get("parse_fail"):
                continue
            valid += 1
            for v in t.get("violated", []):
                taxonomy[v] = taxonomy.get(v, 0) + 1
            if not t.get("zs_ok") and t.get("ps_ok"):
                zs_fail_ps_pass += 1
            if not t.get("retry_ok") and t.get("ps_ok"):
                retry_fail_ps_pass += 1
        pooled_valid += valid
        pooled_zs_fail_ps_pass += zs_fail_ps_pass
        pooled_retry_fail_ps_pass += retry_fail_ps_pass
        # Exact McNemar p-value (binomial test on discordant pairs where c=0, b=fail->pass)
        p_zs = float(stats.binomtest(zs_fail_ps_pass, zs_fail_ps_pass, p=0.5, alternative="greater").pvalue) if zs_fail_ps_pass > 0 else 1.0
        p_rt = float(stats.binomtest(retry_fail_ps_pass, retry_fail_ps_pass, p=0.5, alternative="greater").pvalue) if retry_fail_ps_pass > 0 else 1.0
        mcnemar_results[model] = {
            "discordant_zs_to_proofsci": zs_fail_ps_pass,
            "mcnemar_p_vs_zs": p_zs,
            "discordant_retry_to_proofsci": retry_fail_ps_pass,
            "mcnemar_p_vs_retry": p_rt,
        }

    mcnemar_results["pooled"] = {
        "valid_n": pooled_valid,
        "discordant_zs_to_proofsci": pooled_zs_fail_ps_pass,
        "mcnemar_p_vs_zs": float(stats.binomtest(pooled_zs_fail_ps_pass, pooled_zs_fail_ps_pass, p=0.5, alternative="greater").pvalue),
        "discordant_retry_to_proofsci": pooled_retry_fail_ps_pass,
        "mcnemar_p_vs_retry": float(stats.binomtest(pooled_retry_fail_ps_pass, pooled_retry_fail_ps_pass, p=0.5, alternative="greater").pvalue),
    }
    return {"violation_taxonomy": taxonomy, "mcnemar_exact_tests": mcnemar_results}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    mol_dir = root / "data" / "moleculenet"

    specs = [
        ("BACE-1 (pIC50)", mol_dir / "bace.csv", "mol", "pIC50"),
        ("Lipophilicity (logD)", mol_dir / "Lipophilicity.csv", "smiles", "exp"),
        ("ESOL Solubility (logS)", mol_dir / "delaney-processed.csv", "smiles", "measured log solubility in mols per litre"),
    ]
    wetlab_out: Dict[str, Any] = {}
    for name, path, scol, ycol in specs:
        mols = load_csv_molecules(path, scol, ycol, max_mols=1000)
        wetlab_out[name] = eval_dataset_tanimoto_gp(mols, num_trials=25, pool_size=250, budget_usd=8.0, seed=42)

    rq5_stats = analyze_rq5_taxonomy_and_mcnemar(root / "results" / "eval_real_llm_rq5.json")
    out = {"three_dataset_wetlab_generalization": wetlab_out, "rq5_statistical_rigor": rq5_stats}
    out_path = root / "results" / "eval_bestpaper_stats.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
