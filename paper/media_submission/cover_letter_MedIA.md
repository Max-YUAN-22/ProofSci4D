# Cover Letter — Medical Image Analysis (MedIA)

**To:** Prof. James S. Duncan and Prof. Nicholas Ayache  
Editors-in-Chief, *Medical Image Analysis* (Elsevier)  
**Date:** December 17, 2026  
**Manuscript Title:** *Beyond Consensus: Verifiable Scientific Decision-Making under Partial Observability in Biomedical AI*  
**Author:** Max Yuan (University of Macau, Macau SAR, China)  
**Publishing Option:** Subscription / Hybrid (\$0 APC)  
**Open-Source Code & Audit Logs:** https://github.com/Max-YUAN-22/ProofSci4D

---

Dear Professors Duncan and Ayache,

We are pleased to submit our original Research Article, **"Beyond Consensus: Verifiable Scientific Decision-Making under Partial Observability in Biomedical AI,"** for consideration in *Medical Image Analysis*.

### Scientific Motivation & Multi-Organ / Cross-Domain Findings ($N=11,911$ Real Instances)
Medical image computing and biomedical AI pipelines routinely infer hidden 3D/4D states from partial observations (surface dental crowns concealing sub-gingival roots and the mandibular canal, 2D axial CT/MRA slices concealing 3D volumetric lesions, or static molecular structures hiding 3D conformational dynamics) under two unaudited assumptions: that lower average 3D reconstruction error guarantees better decisions, and that unanimous ensemble consensus certifies safety.

Across **seven real multimodal benchmarks totaling 11,911 instances**---**three 3D clinical imaging cohorts** (ToothFairy3 3D/4D dental CBCT, $N=527$ scans; LIDC-IDRI 3D lung CT, $N=1,633$; IntrA 3D brain MRA aneurysms, $N=1,908$) plus **3D structure-based drug design** (10 RCSB PDB 3D crystal pockets $\times$ RDKit ETKDGv3; 1,000 complexes) and **three wet-lab MoleculeNet datasets** ($N=6,841$)---we establish:
1. **3D Reconstruction--Decision Inversion & 13-Model SOTA Benchmark:** On 521 unseen CBCT hemijaws, deterministic 3D root Chamfer error exhibits perfect negative correlation with reliability ($\rho=-1.00$), and sharper PyTorch `Deep_3D_CVAE` (`0.967 mm`) underperforms coarser `PointNet` and `Deep_3D_Ensemble_6`.
2. **Outperforming Split Conformal & Eliminating Deep Ensemble FCR:** On identical 5-fold PointNet, ProofSci4D outperforms MC-Dropout (`4.76%` vs `17.02%` FCR, $p=1.73\times 10^{-18}$), Hetero-NLL (`8.04%`), and Split Conformal Prediction (`6.25%` FCR at lower coverage), while cutting PyTorch 3D Deep Ensemble FCR to **0.00%** (`0/75`, $p=2.33\times 10^{-10}$) and 4D orthodontic intrusion false-safe FCR to **0.00%**.
3. **Finite-Sample PAC Theory & Multi-Organ / 3D SBDD Universality:** We prove a distribution-free finite-sample FCR bound (Theorem 1), demonstrate $>70\%$ FCR reduction under clinical 0.25--0.50 mm IOS--CBCT registration jitter at $+0.08\,\mathrm{ms}$ overhead, and replicate false-consensus collapse on 3D brain MRA (`7.05% -> 2.70%`, $p=1.22\times 10^{-4}$), 3D lung CT (`2.09% -> 0.00%`), 3D PDB docking (`40.82% -> 9.09%`, $p=3.81\times 10^{-6}$), and wet-lab Lipophilicity (`11.63% -> 0.60%`, $p=1.40\times 10^{-104}$).

All code, dual-engine independent verifiers, and per-case JSONL audit logs are openly available under the MIT License. This manuscript is original and not under consideration elsewhere.

Sincerely,  
**Max Yuan**  
University of Macau, Macau SAR, China
