# Cover Letter — IEEE Journal of Biomedical and Health Informatics (IEEE JBHI)

**To:** Prof. Dimitrios I. Fotiadis  
Editor-in-Chief, *IEEE Journal of Biomedical and Health Informatics* (IEEE JBHI)  
**Date:** December 17, 2026  
**Manuscript Title:** *Beyond Consensus: Detecting Missing Anatomical Hypotheses, 3D Reconstruction--Decision Inversion, and 4D Decision Horizons under Partial Observability*  
**Author:** Max Yuan  
**Manuscript Length:** 9 pages (IEEEtran two-column; within IEEE JBHI's 10-page free limit)  
**Publishing Model:** Traditional / Subscription (Hybrid, \$0 APC)  
**Open-Source Code & Audit Logs:** https://github.com/Max-YUAN-22/ProofSci4D

---

Dear Professor Fotiadis,

We are pleased to submit our original Regular Paper, **"Beyond Consensus: Detecting Missing Anatomical Hypotheses, 3D Reconstruction--Decision Inversion, and 4D Decision Horizons under Partial Observability,"** for consideration in the *IEEE Journal of Biomedical and Health Informatics*.

### Relevance to IEEE JBHI & Key Contributions
Clinical decision-support and 3D/4D biomedical imaging systems routinely infer hidden anatomy from partial observations (e.g., sub-gingival dental roots and mandibular nerve-canal clearances from visible intraoral crowns) and evaluate models via average geometric overlap (Chamfer/Dice) or ensemble agreement.

Using all **527 real 3D CBCT scans** from ToothFairy3 (529 eligible hemijaws across 309 patients; 521 strictly unseen; 100% dual-engine Euclidean cross-check) plus a cross-domain external validation on **5,713 real wet-lab molecules** from MoleculeNet (total **6,234 real biomedical and chemical instances**), we demonstrate and resolve four critical safety failure modes:

1. **Pervasive Rank Reversals & $30\times$ Scaling Plateau:** Partial crown observations (4--6 mm) reverse true nearest-molar proximity to the mandibular canal in **24.0%--24.8%** of real hemijaws, and scaling leave-one-patient-out libraries $30\times$ ($M=10 \rightarrow 309$ patients) leaves unanimous false consensus plateaued at **10.9%--12.9%** FCR with **20.5%** missing-world height out-of-support.
2. **3D Reconstruction--Decision Inversion Across Deterministic & PyTorch Deep Models:** Across four deterministic 3D predictors, root Chamfer error exhibits a perfect negative rank correlation with decision reliability (Spearman $\rho=-1.00$). Under 5-fold patient-grouped cross-validation, a sharper PyTorch 3D Conditional Point-VAE (`0.967 mm` Chamfer) still achieves lower decision reliability (`73.51%`) than a coarser 6-member PyTorch 3D Deep Ensemble (`1.293 mm`, `77.16%`).
3. **Model-Agnostic ProofSci4D V2 Recovery & 4D Safety Horizon ($T^*$):** Even unanimous PyTorch 3D neural consensus suffers **10.89%--13.57%** FCR. Plugging our ProofSci4D V2 support guard onto the PyTorch 3D Deep Ensemble eliminates false certifications completely (**0.00% FCR**, 0/75; two-sided exact McNemar $p=2.33\times 10^{-10}$) and reduces 3D CVAE FCR to **3.17%** ($p=2.91\times 10^{-11}$). Under 16-stage 4D orthodontic intrusion ($0\rightarrow 4.0\,\mathrm{mm}$), V2 reduces 4D false-safe FCR from **11.63%--22.22%** to **0.00%** at 2.0 and 4.0 mm, achieves the lowest selective risk (**AURC = 0.1253**), and maintains **$>70\%$ FCR reduction** under clinical 0.25--0.50 mm IOS--CBCT registration jitter.
4. **Cross-Domain Biomedical Generalization ($N=5,713$):** Under strict leave-same-scaffold-out splits, V2 slashes false consensus on BACE-1 (**18.60% $\rightarrow$ 13.28%**, $p=1.42\times 10^{-14}$) and Lipophilicity (**9.70% $\rightarrow$ 2.60%**, $p=1.15\times 10^{-41}$), with consistent Decision-Aware VoI/\$ Pareto dominance.

All source code, dual-engine verifiers, and per-case JSONL audit logs are openly available under the MIT License. This manuscript is original and is not under consideration elsewhere.

Sincerely,  
**Max Yuan**
