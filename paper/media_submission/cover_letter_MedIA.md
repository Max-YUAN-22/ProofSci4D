# Cover Letter — Medical Image Analysis (MedIA)

**To:** Prof. James S. Duncan and Prof. Nicholas Ayache  
Editors-in-Chief, *Medical Image Analysis* (Elsevier)  
**Date:** December 17, 2026  
**Manuscript Title:** *Beyond Consensus: Detecting Missing Anatomical Hypotheses, 3D Reconstruction--Decision Inversion, and 4D Decision Horizons under Partial Observability*  
**Author:** Max Yuan  
**Publishing Option:** Subscription / Hybrid (\$0 APC)  
**Open-Source Code & Audit Logs:** https://github.com/Max-YUAN-22/ProofSci4D

---

Dear Professors Duncan and Ayache,

We are pleased to submit our original Research Article, **"Beyond Consensus: Detecting Missing Anatomical Hypotheses, 3D Reconstruction--Decision Inversion, and 4D Decision Horizons under Partial Observability,"** for consideration in *Medical Image Analysis*.

### Why This Manuscript Fits *Medical Image Analysis*
Across 3D/4D medical image computing and computer-assisted interventions, clinical AI pipelines routinely reconstruct hidden anatomy from partial observations (e.g., inferring sub-gingival dental roots and mandibular nerve-canal clearances from surface intraoral crowns) and evaluate performance using average geometric overlap metrics (Chamfer distance, Dice) or ensemble agreement.

Using all **527 real 3D CBCT scans** from ToothFairy3 (529 eligible mandibular molar--canal hemijaws across 309 patients; 521 strictly unseen held-out hemijaws; 100% dual-engine Euclidean distance cross-check) under strict observation immutability and zero same-patient leakage, we uncover four findings directly relevant to the MedIA community:

1. **Pervasive Partial-Observability Rank Reversals & Scaling Plateau:** Crown-only observations (4--6 mm) reverse true nearest-molar proximity to the mandibular canal in **24.0%--24.8%** of real hemijaws, and scaling leave-one-patient-out reference cohorts 30× ($M=10 \rightarrow 309$ patients) leaves unanimous false consensus plateaued at **10.9%--12.9%** FCR with **20.5%** missing-world height out-of-support.
2. **Perfect 3D Reconstruction--Decision Rank Inversion (Spearman $\rho = -1.00$):** Across four leave-one-patient-out deterministic 3D root predictors on 521 unseen hemijaws, the sharpest 3D reconstruction (`0.857 mm` Chamfer) yields the *lowest* clinical decision reliability (`71.79%`), while the coarsest template (`2.090 mm` Chamfer) yields the highest deterministic reliability (`75.43%`).
3. **Sample-Size Consensus Paradox in Learned 3D Generative Models:** In a 5-fold patient-grouped conditional Bayesian PCA-Gaussian 3D root generator, drawing more posterior samples ($K=6 \rightarrow 12 \rightarrow 24$) monotonically *worsens* unanimous FCR (**20.71% $\rightarrow$ 24.32% $\rightarrow$ 32.56%**) due to unimodal tail collapse—demonstrating why preserving empirical anatomical multimodality is critical for safe medical certification.
4. **ProofSci4D V2: 3D/4D Recovery & Cross-Domain Generalization ($N=6,234$):** Our support-guarded, decision-aware Value-of-Information (VoI/\$) framework raises 3D decision reliability to **94.15%** (FCR **5.85%**, two-sided exact McNemar $p=6.10\times 10^{-5}$), reduces 16-stage 4D orthodontic intrusion false-safe FCR from **11.63%--22.22%** down to **0.00%** at 2.0 and 4.0 mm, and generalizes identically to 5,713 real wet-lab molecules (MoleculeNet BACE-1 $p=1.42\times 10^{-14}$; Lipophilicity $p=1.15\times 10^{-41}$).

All code, dual-engine independent verifiers, per-case JSONL audit logs, and figure reproduction scripts are openly available under the MIT License. This manuscript is original, has not been published previously, and is not under consideration by any other journal.

We thank you for considering our work for *Medical Image Analysis*.

Sincerely,  
**Max Yuan**
