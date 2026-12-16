# Medical Image Analysis (MedIA) Submission Checklist

## 1. Ready-to-Upload Package (`paper/media_submission/`)
| Elsevier Editorial Manager Item | File Path | Status |
| :--- | :--- | :--- |
| **Manuscript (`elsarticle` LaTeX)** | `paper/media_submission/ProofSci4D_MedIA.tex` | ✅ Ready (`review` mode for submission; switch line 4 to `final,5p,times,twocolumn` for 2-column preview) |
| **Bibliography** | `paper/references.bib` | ✅ Ready (referenced via `\bibliography{../references}`) |
| **Highlights (3–5 bullets, ≤85 chars)** | `paper/media_submission/highlights.md` | ✅ Ready (character counts verified ≤ 85) |
| **Graphical Abstract (300 DPI)** | `paper/media_submission/graphical_abstract_media.png` / `.pdf` | ✅ Ready (3300 × 1320 px, visually verified) |
| **Cover Letter** | `paper/media_submission/cover_letter_MedIA.md` | ✅ Ready (Hybrid / \$0 APC subscription option noted) |
| **Figure 1 (Full 527-Scan Discovery)** | `results/v2_tf3/fig_v2_nature_toothfairy527.pdf` | ✅ Visually verified |
| **Figure 2 (3D Counterexamples)** | `results/v2_tf3/fig_v2_3d_counterexamples.pdf` | ✅ Visually verified |
| **Figure 3 (Inversion & 4D Horizon)** | `results/v2_tf3/fig_v2_4d_horizon.pdf` | ✅ Visually verified |
| **Figure 4 (Learned Paradox & AIDD)** | `results/v2_tf3/fig_v2_universal_cvae_aidd.pdf` | ✅ Visually verified |
| **Figure 5 (AURC, Ablation & Noise Audit)** | `results/v2_tf3/fig_v2_media_bestpaper_audit.pdf` | ✅ Visually verified |
| **Supplementary Material (Tables S1–S3)** | `paper/media_submission/Supplementary_Material_MedIA.tex` | ✅ Ready |

## 2. One-Click Overleaf Compilation
1. Open [Overleaf](https://www.overleaf.com) → **New Project** → **Import from GitHub** → select `Max-YUAN-22/ProofSci4D`.
2. In Overleaf **Menu → Main document**, select `paper/media_submission/ProofSci4D_MedIA.tex`.
3. Click **Recompile** (`pdfLaTeX`, `elsarticle.cls` is pre-installed on Overleaf) to generate the submission PDF.
4. For Elsevier submission, uncomment `\linenumbers` (line 45) if you want line numbering enabled for reviewers.

## 3. Publishing Model Note (Hybrid / \$0 APC)
- *Medical Image Analysis* (Elsevier) is a **Hybrid** journal.
- During Editorial Manager submission / post-acceptance rights selection, choose **"Subscription"** (not Gold Open Access) to publish with **\$0 APC**, while keeping your arXiv preprint and GitHub repository openly accessible.
