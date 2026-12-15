# Cover Letter — Springer Nature Hybrid Journal Submission

**To:** The Editor-in-Chief, *Nature Computational Science* (or *Automated Software Engineering*, Springer Nature)  
**Date:** December 16, 2026  
**Manuscript Title:** *ProofSci4D: Proof-Carrying 4D Scientific Agency via Declarative Contracts, Z3 Counterexample-Guided Minimal Repair, and Epistemic Multi-Fidelity Compute Allocation*  
**Author:** Max Yuan  
**Code & Reproducibility Artifact:** https://github.com/Max-YUAN-22/ProofSci4D

---

Dear Editor,

We are pleased to submit our manuscript, **"ProofSci4D: Proof-Carrying 4D Scientific Agency via Declarative Contracts, Z3 Counterexample-Guided Minimal Repair, and Epistemic Multi-Fidelity Compute Allocation,"** for consideration as an original Research Article.

### Why This Work Matters Now
Autonomous scientific agents and neural world models are rapidly moving from static 3D inference into closed-loop **4D spatiotemporal engineering**—including biomolecular binding dynamics in AI-driven drug discovery (4D-AIDD) and dynamic orthodontic/occlusal treatment planning (4D-Dental). A widespread belief in the community is that next-generation frontier reasoning models will naturally eliminate workflow and safety failures.

Our live empirical study across three late-2026 frontier models (**GPT-6.1-Sol**, **Claude Sonnet 5.5**, and **Gemini 4 Neon**) directly challenges this assumption: even frontier models violate real physical, clinical, and budget invariants on **40.7%** of zero-shot 4D scientific plans, and blind error-log retries still leave **30.5%** unsafe after consuming nearly 15,000 extra tokens.

### Key Scientific Advances
1. **Proof-Carrying 4D Agency (Z3 CEGSS):** Rather than relying on probabilistic LLM retries, ProofSci4D couples a 5-pass static workflow verifier with an optimizing Z3 SMT solver that issues SHA-256 safety certificates and synthesizes $L_1$-minimal feasible parameter repairs in **4–29 ms** with zero extra LLM tokens—raising pooled frontier-LLM compliance from **59.3% to 100.0%** (exact McNemar $p = 5.96 \times 10^{-8}$ vs. zero-shot; $p = 3.81 \times 10^{-6}$ vs. blind retry), while achieving **100.0%** honest `UNSAT` detection on infeasible boundary cases.
2. **Coupled Systems + Epistemic Runtime:** We unify critical-path DAG scheduling (ATSLP, up to **21.9%** makespan reduction), two-tier content-addressed/prefix caching (HCMPL, **-71.2%** cost and **-83.3%** real RDKit+Trimesh tool calls), and online **Tanimoto-Kernel GP $\mathrm{VoI}/\$$** multi-fidelity allocation.
3. **Rigorous Multi-Dataset Real Wet-Lab Validation & Honest Boundaries:** Across 3,000 real molecules from three MoleculeNet wet-lab datasets (BACE-1 $\mathrm{pIC}_{50}$, ESOL $\log S$, and Lipophilicity $\log D$), Tanimoto-GP $\mathrm{VoI}/\$$ achieves statistically significant gains on both **ESOL solubility** ($p = 2.65 \times 10^{-5}$, Cohen's $d = 1.258$, $-64.8\%$ regret) and **BACE-1 potency** ($p = 0.0172$, $d = 0.504$, $-22.9\%$ regret), while honestly characterizing its boundary behavior on flat-SAR lipophilicity landscapes.

### Cover Art Suggestion
We have also prepared an original scientific cover illustration (`paper/cover_art_proofsci4d.jpg`) depicting the unification of microscale 4D protein-binder dynamics and macroscale 4D translucent dental alignment trajectories through a central glowing geometric SMT proof lattice.

This manuscript is original, has not been published elsewhere, and is not under consideration by any other journal. All code, datasets scripts, live LLM JSON traces, and one-command reproduction pipelines are publicly archived under the MIT License.

Sincerely,  
**Max Yuan**
