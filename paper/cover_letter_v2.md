# Cover Letter (V2) — Springer Nature / Medical Image Analysis Submission

**To:** The Editor-in-Chief, *Nature Computational Science* (or *Medical Image Analysis*)  
**Date:** December 17, 2026  
**Manuscript Title:** *Beyond Consensus: Detecting Missing Anatomical Hypotheses, Reconstruction–Decision Inversion, and 4D Decision Horizons under Partial Observability*  
**Author:** Max Yuan  
**Code & Reproducibility Repository:** https://github.com/Max-YUAN-22/ProofSci4D

---

Dear Editor,

We are pleased to submit our original Research Article, **"Beyond Consensus: Detecting Missing Anatomical Hypotheses, Reconstruction–Decision Inversion, and 4D Decision Horizons under Partial Observability,"** for consideration.

### Scientific Motivation & Key Discoveries
Across 3D/4D medical planning and scientific AI, two assumptions remain widely accepted: (1) lower average 3D geometric reconstruction error (e.g., Chamfer distance) yields more reliable clinical decisions, and (2) unanimous consensus across multiple observation-consistent counterfactual reconstructions certifies decision safety.

Using all **527 real 3D CBCT scans** from ToothFairy3 (529 eligible mandibular molar--canal hemijaws across 309 patients; 521 strictly unseen held-out hemijaws; 100% dual-engine brute-force geometric cross-check), we empirically and theoretically refute both assumptions:
1. **Pervasive Rank Reversals:** Partial crown observations (4--6 mm) flip nearest-molar proximity to the mandibular canal in **24.0%--24.8%** of real hemijaws.
2. **30× Reference Scaling Does Not Eliminate False Consensus:** Scaling the leave-one-patient-out donor cohort from 10 to 309 distinct patients leaves unanimous-consensus False Certification Rate (FCR) plateaued at **10.9%--12.9%**, with **20.5%** of true molar height differences falling outside matched donor support (*missing worlds*).
3. **Perfect 3D Reconstruction--Decision Rank Inversion (Spearman $\rho = -1.00$):** Across four leave-one-patient-out deterministic 3D root predictors on 521 unseen hemijaws, the sharpest 3D reconstruction (`0.857 mm` Chamfer) achieves the *lowest* decision reliability (`71.79%`), whereas the coarsest template (`2.090 mm` Chamfer) achieves the highest deterministic reliability (`75.43%`).
4. **Decision-Aware Evidence Recovery & 4D Horizon ($T^*$):** Prioritizing low-cost tooth-height verification on thin-margin and crown-conflicting unanimous cases raises decision reliability to **94.15%** (FCR **5.85%**; two-sided exact McNemar $p = 6.10 \times 10^{-5}$ vs. naive consensus). Under 16-stage 4D orthodontic intrusion ($0 \rightarrow 4.0\,\mathrm{mm}$), **88.87%** of unseen patients encounter counterfactual safety conflicts, and our margin+support guarded certification cuts 4D nerve-canal false-safe FCR from **11.63%--22.22%** down to **0.00%** at 2.0 mm and 4.0 mm.
5. **Sample-Size Consensus Paradox in Learned 3D Generative Models:** In a 5-fold patient-grouped conditional Bayesian PCA-Gaussian 3D root generator on 521 unseen hemijaws, drawing more posterior samples ($K=6 \rightarrow 12 \rightarrow 24$) monotonically *worsens* unanimous FCR (**20.71% $\rightarrow$ 24.32% $\rightarrow$ 32.56%**) due to unimodal posterior bias, proving why non-parametric real-anatomy counterfactuals achieve 5.6× lower FCR at 4× higher coverage.
6. **Cross-Domain Universality on Real Wet-Lab AIDD ($N=5,713$ Molecules; Total $N=6,234$ Real Instances):** Applying the exact same ProofSci4D V2 framework to MoleculeNet BACE-1 ($N=1,513$) and Lipophilicity ($N=4,200$) under strict leave-same-scaffold-out splits reveals 18.60% and 9.70% naive false consensus rates, which ProofSci4D V2 reduces to **13.28%** ($p = 1.42 \times 10^{-14}$) and **2.60%** ($p = 1.15 \times 10^{-41}$), with consistent Decision-Aware VoI/\$ Pareto dominance over random querying.

All source code, per-case JSONL audit logs, and figure reproduction scripts are publicly archived under the MIT License. This manuscript is original and not under consideration elsewhere.

Sincerely,  
**Max Yuan**
