"""Generate publication-quality Springer Nature vector PDF + 300 DPI PNG figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_all_figures(summary_path: Path, out_dir: Path) -> None:
    data: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    })

    # Figure 1: Cost vs. Silent Fault Leaks & Cache Efficiency across Baselines/Ablations
    camp = data["rq2_rq3_real_science_campaign"]
    methods = list(camp.keys())
    short_labels = ["ReAct", "LangGraph", "AutoGen", "Ours\n(NoCache)", "Ours\n(NoATSLP)", "SciAgentDSL\n(Full)"]
    costs = [camp[m]["total_cost_usd"] for m in methods]
    tools = [camp[m]["tool_calls_executed"] for m in methods]
    leaks = [camp[m]["silent_fault_leaks"] for m in methods]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    colors = ["#8c8c8c", "#7f9bb3", "#6b8ba4", "#e09f3e", "#4c956c", "#1d4e89"]

    axes[0].bar(short_labels, costs, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_title("(a) Total Campaign Cost (USD)")
    axes[0].set_ylabel("Cost (USD)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for idx, val in enumerate(costs):
        axes[0].text(idx, val + 0.12, f"${val:.2f}", ha="center", va="bottom", fontsize=8)

    axes[1].bar(short_labels, tools, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].set_title("(b) Executed Scientific Tool Calls")
    axes[1].set_ylabel("Tool Invocations")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for idx, val in enumerate(tools):
        axes[1].text(idx, val + 2.0, str(val), ha="center", va="bottom", fontsize=8)

    axes[2].bar(short_labels, leaks, color=["#c1121f" if v > 0 else "#2a9d8f" for v in leaks], edgecolor="black", linewidth=0.6)
    axes[2].set_title("(c) Silent Scientific Fault Leaks")
    axes[2].set_ylabel("Leaked Faulty Workflows")
    axes[2].set_ylim(0, max(leaks + [7]))
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    for idx, val in enumerate(leaks):
        axes[2].text(idx, val + 0.15, str(val), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "fig1_campaign_comparison.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_campaign_comparison.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Figure 2: Wide-DAG ATSLP vs FIFO Makespan Speedup
    wide = data["rq3_wide_dag_atslp"]
    worker_labels = ["2 Workers", "4 Workers"]
    fifo_vals = [wide["workers_2"]["fifo_mean_ms"], wide["workers_4"]["fifo_mean_ms"]]
    atslp_vals = [wide["workers_2"]["atslp_mean_ms"], wide["workers_4"]["atslp_mean_ms"]]

    x = np.arange(len(worker_labels))
    width = 0.34
    fig2, ax = plt.subplots(figsize=(5.6, 3.6))
    b1 = ax.bar(x - width / 2, fifo_vals, width, label="FIFO Scheduler", color="#9aa5b1", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + width / 2, atslp_vals, width, label="ATSLP Critical-Path Scheduler", color="#1d4e89", edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(worker_labels)
    ax.set_ylabel("Mean Makespan (ms)")
    ax.set_title("Wide Heterogeneous DAG (12 Fast + 3 Heavy Chains)")
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    fig2.savefig(out_dir / "fig2_atslp_wide_dag.pdf", bbox_inches="tight")
    fig2.savefig(out_dir / "fig2_atslp_wide_dag.png", bbox_inches="tight", dpi=300)
    plt.close(fig2)


def generate_2027_4d_figure(eval_2027_path: Path, out_dir: Path) -> None:
    """Generate Figure 3: Z3 CEGSS 4D Repair Latency + Large-Pool Epistemic VoI/$ Discovery."""
    data: Dict[str, Any] = json.loads(eval_2027_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    })

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))

    # Panel (a): Z3 SMT Proof & Minimal Repair Latency Boxplot
    aidd_t = data["cegss_z3_4d_repair"]["4d_aidd"]["all_times_ms"]
    dental_t = data["cegss_z3_4d_repair"]["4d_dental"]["all_times_ms"]
    bp = axes[0].boxplot(
        [aidd_t, dental_t],
        tick_labels=["4D-AIDD\n(Binder + MD)", "4D-Dental\n(Ortho + Anatomy)"],
        patch_artist=True,
        widths=0.45,
    )
    for patch, color in zip(bp["boxes"], ["#4c956c", "#1d4e89"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    axes[0].set_ylabel("Z3 Proof + Minimal Repair Time (ms)")
    axes[0].set_title("(a) Z3 CEGSS 4D Synthesis Latency (100% Repaired)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel (b): Large-Pool (N=300, $8 budget) Epistemic VoI/$ vs Baselines
    large = data["epistemic_voi_large_pool_300"]
    labels = ["Uniform 4D", "Greedy\n3D -> 4D", "Epistemic\nVoI/$ (Ours)"]
    keys = ["uniform_4d", "greedy_3d_then_4d", "epistemic_voi"]
    means = [large[k]["mean_best_4d_quality"] for k in keys]
    stds = [large[k]["std_best_4d_quality"] for k in keys]
    colors = ["#8c8c8c", "#c1121f", "#1d4e89"]

    bars = axes[1].bar(labels, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Best Confirmed 4D Quality Score")
    axes[1].set_title("(b) Large-Pool 4D Discovery (N=300, $8 Budget)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, means):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.04, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "fig3_2027_4d_proof_and_voi.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_2027_4d_proof_and_voi.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def generate_real_empirical_figure(
    llm_rq5_path: Path,
    real_data_path: Path,
    out_dir: Path,
) -> None:
    """Generate Figure 4: Real 3-Frontier-LLM RQ5 + Real MoleculeNet BACE-1 pIC50 Discovery."""
    llm_data: Dict[str, Any] = json.loads(llm_rq5_path.read_text(encoding="utf-8"))
    real_data: Dict[str, Any] = json.loads(real_data_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    })

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9))

    # Panel (a): Real 3-Frontier-LLM Compliance Rate (%)
    models = ["gpt-6.1-sol", "claude-sonnet-5-5", "gemini-4-neon"]
    display = ["GPT-6.1-Sol", "Claude Sonnet 5.5", "Gemini 4 Neon"]
    zs = [llm_data[m]["zero_shot_safe_rate"] * 100.0 for m in models]
    rt = [llm_data[m]["blind_retry_safe_rate"] * 100.0 for m in models]
    ps = [llm_data[m]["proofsci4d_safe_rate"] * 100.0 for m in models]

    x = np.arange(len(models))
    w = 0.25
    b1 = axes[0].bar(x - w, zs, w, label="Zero-Shot LLM", color="#c1121f", edgecolor="black", linewidth=0.6)
    b2 = axes[0].bar(x, rt, w, label="Blind Error-Log Retry", color="#e09f3e", edgecolor="black", linewidth=0.6)
    b3 = axes[0].bar(x + w, ps, w, label="ProofSci4D Z3 CEGSS (Ours)", color="#1d4e89", edgecolor="black", linewidth=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(display)
    axes[0].set_ylim(0, 118)
    axes[0].set_ylabel("Verified 4D Safety Compliance (%)")
    axes[0].set_title("(a) RQ5: Real Frontier LLMs on 4D-AIDD & 4D-Dental")
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8)

    # Panel (b): Real MoleculeNet BACE-1 Experimental pIC50 with 95% Bootstrap CI
    bace = real_data["real_moleculenet_bace_voi"]["strategies"]
    s_keys = ["uniform_4d", "greedy_3d_then_4d", "epistemic_tanimoto_gp"]
    s_labels = ["Uniform 4D\n(Random)", "Greedy\n3D -> 4D", "ProofSci4D\nTanimoto-GP VoI/$"]
    means = [bace[k]["mean_best_pIC50"] for k in s_keys]
    lo_err = [max(0.0, bace[k]["mean_best_pIC50"] - bace[k]["ci95_best_pIC50"][0]) for k in s_keys]
    hi_err = [max(0.0, bace[k]["ci95_best_pIC50"][1] - bace[k]["mean_best_pIC50"]) for k in s_keys]
    colors = ["#8c8c8c", "#c1121f", "#1d4e89"]

    bars2 = axes[1].bar(s_labels, means, yerr=[lo_err, hi_err], capsize=4, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].set_ylim(0, 10.2)
    axes[1].set_ylabel("Best Confirmed Wet-Lab pIC50 (95% CI)")
    axes[1].set_title("(b) Real MoleculeNet BACE-1 Discovery (p = 0.017)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars2, means):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "fig4_real_llm_rq5_and_bace.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig4_real_llm_rq5_and_bace.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

