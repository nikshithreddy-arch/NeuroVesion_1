# NeuroVision — Project Notes and Experimental Record

## 1. Project History
- **Phases 1–2 (exploratory prototype):** Local Streamlit prototype (`neurovision_prototype`) and early EEG-to-image retrieval setups on THINGS-EEG2 Subject 01. These phases inspected the same 200-image test gallery, so Phase 3 treats it as a **fixed concept-held-out benchmark**, not an uninspected external holdout. Exact script/config differences from Phases 1–2: UNKNOWN – fill in.
- **Phase 3 (frozen controlled ablation):** Code frozen at commit `ea732bfafc8646fbf5601ba0687136676f69a827` (clean tree), together with the visual-feature cache, dataset manifests, and evaluation scripts, before any test evaluation. 8 configurations x 3 training seeds (42, 123, 2026) = 24 completed runs on Kaggle T4 GPUs (cuDNN deterministic on, `deterministic_algorithms=False`). Three A3 attempts failed before epoch 1 (missing `torch_geometric`); after installing it, all three A3 seeds completed. Failed attempts are excluded from results and kept in the execution ledger.
- **Manuscript audit and polish:**
  - All metrics checked against `master_runs.csv` and `phase3_repeat_curve.csv`.
  - A3 vs. C0 dispersion stated as ~3.6x seed SD (not "tripled variance"); "largest SD" narrowed to primary R@1; A3 single-trial rank shift called "suggestive" (overlapping 1-SD intervals, n=3).
  - Causal wording softened: Block A compares whole encoder families ("Transformer-based encoders outperformed EEGNet"), not self-attention alone; fusion gain described as "average", not "consistent".
  - Trial-count discrepancy explained in Section III-A; Table V `\resizebox` removed; Fig. 1 rebuilt in TikZ.
  - IEEE AI disclosure added (Acknowledgment) plus a Data and Code Availability section.

## 2. Key Findings and Rationale (wording matches the paper — keep it hedged)
- **Linear image head (C0) vs. 2-layer MLP (C2):** MLP gives the largest drop (−10.67 pp R@1). A *plausible explanation* is that the high-capacity head overfits the 1,571 training concepts instead of preserving stable visual directions; this was not directly tested.
- **MVNN (C0, D2 vs. D3):** Disabling MVNN drops R@1 by 8.33 pp (18.17% vs. 26.50%), indicating whitening is strongly beneficial in this setting. Fixed lambda = 0.05 (D2) is within 0.17 pp of C0 on R@1 and slightly higher on R@5/R@10/MRR; n=3 cannot separate them.
- **Fused visual target (C0 vs. B1, B2):** 896-D fusion beats CLIP-only by 4.33 pp and DINOv2-only by 4.00 pp on average, suggesting complementary semantic and perceptual cues.
- **Encoder family (C0 vs. A1, A3):** Transformer-based encoders (C0 26.50%, A3 23.50%) outperform EEGNet (A1 19.67%, −6.83 pp). A3 does not beat C0 and has ~3.6x the primary R@1 seed SD (3.61% vs. 1.00%). Encoders differ in several components, so no single module is credited.
- **Pre-encoding signal averaging vs. post-encoding embedding averaging:** Signal averaging wins in all 8 configs (+0.67 to +4.00 pp), *consistent with* removing zero-mean noise before nonlinear processing and with the in-training repeat augmentation (p = 0.5, up to 4 repeats).
- **Loss:** stimulus-masked symmetric InfoNCE (tau = 0.07, epsilon = 0.1); off-diagonal pairs with the same stimulus ID are masked so repeats are not treated as negatives.

## 3. Canonical Result Tables

### Table I — Subject 01 split
| Partition | Images | Concepts | EEG trials |
| :--- | :---: | :---: | :---: |
| Training | 15,710 | 1,571 | 63,480 |
| Validation | 830 | 83 | 3,360 |
| Training–validation pool | 16,540 | 1,654 | 66,840 |
| Held-out test | 200 | 200 | 16,224 |

### Table IV — Primary all-repeats signal-averaged retrieval (mean ± sample SD, n = 3 seeds)
| Configuration | R@1 (%) | R@5 (%) | R@10 (%) | MRR |
| :--- | :---: | :---: | :---: | :---: |
| C0: Conformer (Anchor) | **26.50 ± 1.00** | 57.33 ± 3.51 | 71.50 ± 1.00 | 0.406 ± 0.012 |
| A1: EEGNet | 19.67 ± 1.89 | 47.67 ± 5.53 | 63.50 ± 4.33 | 0.327 ± 0.028 |
| A3: GNN-Conformer | 23.50 ± 3.61 | 54.00 ± 4.50 | 66.33 ± 2.75 | 0.375 ± 0.036 |
| B1: CLIP-Only | 22.17 ± 3.21 | 53.83 ± 3.88 | 69.17 ± 3.21 | 0.377 ± 0.026 |
| B2: DINOv2-Only | 22.50 ± 1.50 | 54.50 ± 0.50 | 69.83 ± 1.76 | 0.375 ± 0.008 |
| C2: MLP Image Head | 15.83 ± 0.58 | 39.33 ± 2.93 | 52.67 ± 4.51 | 0.278 ± 0.013 |
| D2: Fixed MVNN (0.05) | 26.33 ± 2.02 | **58.33 ± 0.76** | **72.83 ± 1.61** | **0.410 ± 0.016** |
| D3: No MVNN | 18.17 ± 2.52 | 47.83 ± 2.02 | 61.50 ± 2.60 | 0.319 ± 0.015 |

### Table V — Secondary protocols, Recall@1 (%)
| Configuration | Emb-Avg E2I | 1-Repeat (k=1) | All-Trials |
| :--- | :---: | :---: | :---: |
| C0: Conformer (Anchor) | **24.50 ± 0.87** | 4.95 ± 0.49 | 5.14 ± 0.38 |
| A1: EEGNet | 18.17 ± 3.62 | 3.18 ± 0.15 | 3.44 ± 0.12 |
| A3: GNN-Conformer | 19.50 ± 1.80 | 4.68 ± 0.19 | **5.49 ± 0.31** |
| B1: CLIP-Only | 21.50 ± 2.00 | 4.62 ± 0.03 | 4.66 ± 0.22 |
| B2: DINOv2-Only | 21.33 ± 3.62 | 4.57 ± 0.16 | 4.88 ± 0.20 |
| C2: MLP Image Head | 12.50 ± 3.12 | 3.12 ± 0.36 | 3.43 ± 0.40 |
| D2: Fixed MVNN (0.05) | 23.67 ± 1.76 | **5.05 ± 0.33** | 5.26 ± 0.33 |
| D3: No MVNN | 16.83 ± 2.75 | 3.18 ± 0.33 | 3.50 ± 0.13 |

### Repeat-scaling summary (`phase3_repeat_curve.csv`)
- C0: 4.95 ± 0.49% (k=1) -> 24.90 ± 0.41% (k=40), ~5.0x.
- D2 at k=40: 25.27 ± 1.00%.
- Middle tier at k=40: A3, B1, B2 (21.62–22.03%).
- Lower tier at k=40: A1 17.18%, D3 16.55%, C2 14.30%.
- Values for k in {2, 5, 10, 20}: CHECK `phase3_repeat_curve.csv`.

## 4. Open To-Dos
- **Mentor review (A. Shilpa Gupta):** decide conference as-is vs. multi-subject journal version.
- **Placeholders in `paper/main.tex`: DONE (2026-12-15):**
  - DONE: `[REPOSITORY URL]` replaced with `https://github.com/nikshithreddy-arch/NeuroVesion_1`. Originally: candidate repo: `nikshithreddy-arch/NeuroVesion_1` (VERIFY spelling "NeuroVesion"; repo must be public and contain the code, configs, split manifests, provenance records, and checkpoint hashes the paper promises).
  - DONE: 5 student ORCID placeholders filled (S. Vamshith, C. S. N. Reddy, C. S. D. Reddy, R. Sharanya, C. Srinidhi).
  - Verify spelling of `cbheeemreddy373@gmail.com`.
- **Multi-subject extension (only if the mentor asks):**
  - Subjects must be pre-specified (01–05 or 01–10), not chosen after seeing results.
  - 5 subjects: all 8 configs x 1 seed on Subjects 02–05 = 32 new runs (~8–24 T4 GPU hours). Use paired t-tests and report per-subject values; two-sided Wilcoxon cannot reach p < 0.05 at n = 5 (minimum p = 0.0625). Small effects (C0 vs. D2, fusion gain) should be reported descriptively.
  - 10 subjects: 72 new runs (~18–54 T4 GPU hours).
  - Preprocess one subject at a time and delete its raw BIDS files (~24 GB raw vs. ~2.4–4.7 GB preprocessed per subject).
  - Run per-subject training on each team member's own Kaggle account; checkpoint and batch runs to survive session limits.
  - If extended: Tables IV/V become mean ± SD across subjects, Fig. 2 is recomputed, and single-subject wording in Title/Abstract/Limitations/Conclusion is revised.
- **Baseline comparison table:** reported 200-way numbers from NICE, ATM, UBP with protocol-difference notes (e.g., 17 posterior vs. 63 channels).

<!-- BEGIN generated by scripts/generate_phase45_docs.py -->
## 5. Phase 4 and Phase 5A Record

- **Tags:** `phase4-frozen` = `ce7a717`; `phase4-go` = `ce7a717`; `phase4-results` = `8d6fe55`; `phase5-frozen` = `1c32831`; `phase5-go` = `1c32831`; `phase5-results` = `80b51c8`.
- **Who ran what:** `docs/PHASE4_ROSTER.md` and `docs/PHASE5_ROSTER.md`.
- **Phase 4 pilot: PASS** (sub-01, C0, seed 42, rebuilt from NEMAR). 7 of 9 metrics equal the Phase 3 run exactly, including R@1. The others differ slightly: `all_trials_e2i_r1` 5.2083 vs 5.2145; `best_val_mrr` 0.133626 vs 0.133624.
- **Phase 4 resume rehearsal: PASS.** The pilot version was attached and resumed at 2026-12-16T06:30:58Z: 24 processed files were restored and verified by SHA-256, and nothing was rebuilt.
- **GPU:** Kaggle offers T4 x2 but no single T4. Every Phase 4 and 5A run set `CUDA_VISIBLE_DEVICES=0` and used `cuda:0` only, as in Phase 3.
- **LF and CRLF:** the 8 rebuilt sub-01 `*_meta.csv` files match the Phase 3 SHA-256 values only after converting LF to CRLF, because Phase 3 was preprocessed on Windows and Phase 4 on Linux. The content is the same.
- **Two old local test failures** (present before this paper pack, not caused by Phase 4 or 5A): `tests/test_eeg_upload.py::test_upload_reaches_shared_pipeline` (KeyError), and `tests/test_vision_pipeline.py`, which cannot be imported because the local `torchvision` does not match `torch` (`torchvision::nms does not exist`). The second stops a plain `pytest` run, so use `--continue-on-collection-errors`.
- **Phase 5 pilot: PASS.** Sub-01 B1 through `run_phase5.py` reproduces the Phase 3 sub-01 B1 seed-42 run exactly on all 9 metrics (`sig_avg_r1`, `sig_avg_r5`, `sig_avg_r10`, `sig_avg_mrr`, `emb_avg_e2i_r1`, `one_repeat_k1_r1`, `all_trials_e2i_r1`, `best_val_mrr`, `best_epoch`), at the precision stored in `master_runs.csv`.
- **Sub-08 V2 stopped at the epoch limit:** its best epoch is 60, the last one allowed. The validation EEG-to-image MRR is 0.2671 at epoch 45 and 0.2677 at epoch 60, and stays between 0.2631 and 0.2677 from epoch 45 on (`history.csv`, `val_e2i_mrr`). The curve is flat there, so there is no sign that the limit cut off a rising curve.
<!-- END generated -->

## 6. Dated Entries

### 2026-12-22 — Checkpoint inventory and backups (supersedes the earlier 96/100 and 99/100 counts)
- **Inventory:** 100 of 100 expected checkpoints listed in the `master_runs.csv` files are verified, plus 12 extra `best.pt` files: **112 unique SHA-256** values. Manifest: `~/neurovision_backup/SHA256SUMS_checkpoints.txt` (112 lines). None were missing, and none came from Vamshith.
- **Recovered Phase 3 sub-01 seed-42 checkpoints:**
  - A1 `68f8579a…`, B1 `e2fc94b3…`, B2 `22421ef3…`: from `sainikshithreddy/metrics-nik-part-2`, Version 1 (2026-12-13).
  - C0 `10ee0848…` (17,476,471 B): from `1.local_archive/C0_s42_ckpt_backup.zip`.
- **Two independent Google Drive copies** (two accounts, owner = me, not shortcuts), verified via Colab:
  - `neurovision_ckpts_99of100.tar` (name kept from the earlier count; it holds 111 of the 112 files): 1,868,912,640 B, SHA-256 `0cf1a873df20e3a80dc926c920ad3aab26a8d4e486fe4346f949f4875e1fa70b`, MD5 `1880f83a076754b4b4d580d8910b5c8b`.
  - `p0_supplement/`: 17 files, 18,479,672 B, including the C0 s42 zip, the Phase 4/5 zips and the 112-line manifest; 12/12 zip checks OK; folder fingerprint `7a2cbdbb4c277b85fca28bb7fd360e3e99d17a4ea6469bceee002dbfd1d0a82a`.
  - The local `raw/` copy was deleted afterwards.
- **Public Kaggle caches** (`b32q`, `h14final`, `h14b11mean`): THINGS (academic use) and THINGS-EEG2 (CC BY 4.0) attribution added; licence set to "Other (specified in description)". The files are unchanged.
