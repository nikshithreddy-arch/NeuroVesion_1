# `RESEARCH_CONTRIBUTION_ASSESSMENT.md` — NeuroVision Scientific Contribution & Scope Assessment

**Baseline Code & Artifact State:** `repo_master` on `master` at commit `03e24ef` (with `origin/master` push and GitHub Release `v1.0-assets` update pending).  
**Task Scope:** **Within-subject, concept-held-out, zero-shot image retrieval** on **THINGS-EEG2, Subject 01** (`1,654` train+val concepts vs. `200` test concepts, `0` concept overlap; test concepts are unseen during training, while the participant `sub-01` is the same across splits).

---

## 1. Epistemic Classification Standard

To maintain strict scientific integrity for mentor and peer review, every claim in this assessment is classified into one of four categories:

* **Completed & Verified:** Directly established in audited repository code, checkpoints, dataset metadata (`train_metadata.csv` and `test_trial_image_mapping.csv`), or logged evaluation runs.
* **Implemented (Engineering / Framework):** Built, syntax/unit-tested, and verified end-to-end in code, without yet serving as a completed multi-seed scientific ablation.
* **Preliminary / Reported Observation:** Observed in single-seed runs or cross-environment checks where a causal explanation is reported rather than isolated by a controlled experiment.
* **Proposed / Phase 3 Work:** Planned experiments or pending release steps not yet executed.

---

## 2. Summary of Contributions & Current Status

| Contribution / Component | Current Status | Verification Basis & Scope Notes |
|---|---|---|
| **Audited concept-disjoint Subject 01 dataset split** | **Completed** | Reconciled `66,840` train+val epochs (`16,540` images, `1,654` concepts; `15,866×4 + 668×5 + 6×6`) and `16,224` test epochs (`200` images, `200` concepts; `80..84` repeats) with `0` concept overlap (`train_metadata.csv` & `test_trial_image_mapping.csv`). |
| **Reproducible EEG–vision training and inference framework** | **Implemented** | Unified config-driven model factory (`eegnet`, `conformer`, `gnn_conformer`), offline raw-to-epoch preprocessing (`src/data/preprocessing.py`), MVNN whitening (`src/data/mvnn.py`), and synchronized deployment (`03e24ef`) with interactive Streamlit inspection (`app.py`). |
| **Conformer and GNN-Conformer empirical results** | **Completed, not controlled against each other** | Verified single-seed (`seed=42`) results exist for v1 Conformer (`16.0%` R@1), v2 Conformer (`25.5%` R@1), Step 3 Option C Conformer (`b32q_linear_head_s42`, ep. 29: `26.0%` reference / `26.5%` local runtime R@1), and v3 GNN-Conformer (`gnn_conformer_s42`, ep. 42: `27.0%` R@1), trained under differing recipes/epochs. |
| **Visual-feature fusion observations** | **Preliminary** | Initial evidence on Subject 01 using concatenated `dinov2_vits14` (`384`-D) + `ViT-B-32` (`512`-D) targets; full three-way isolation (`CLIP-only` vs. `DINO-only` vs. `fused`), QuickGELU vs. GELU, and `linear` vs. `mlp` head ablations are incomplete. |
| **Retrieval aggregation protocol evaluation** | **Completed, with protocols separately reported** | Separately logged single-trial ($k=1$), $k$-repeat curves ($k \in \{1,2,5,10,20,40\}$), all-repeats signal averaging before encoding (`i2e`), and embedding-level averaging (`e2i`) without conflating protocols. |
| **Controlled multi-seed architecture comparison** | **Phase 3** | Multi-seed ($\text{seed} \in \{42, 123, 2026\}$) runs holding visual targets, MVNN, augmentation, and optimizer fixed across `EEGNet`, `EEGConformer`, and `GNNConformer` are planned for Phase 3. |
| **Controlled CLIP / DINO / fusion & MVNN ablations** | **Phase 3** | Controlled isolation of visual target subsets (`CLIP`, `DINOv2`, `CLIP+DINOv2`), projection heads (`linear` vs. `mlp`), and MVNN shrinkage (`auto` vs. fixed vs. none) is planned for Phase 3. |
| **Cross-subject generalization** | **Not evaluated** | All data, MVNN matrices, and checkpoints are restricted to Subject 01 (`sub-01`). |

---

## 3. Core Scientific & Engineering Contributions (Scoped)

### 3.1 Implemented Experimental Framework & Preliminary Empirical Investigation
NeuroVision establishes an implemented experimental framework and preliminary empirical investigation of EEG encoder architectures, visual target representations, and retrieval aggregation protocols. The current results provide initial single-subject evidence from Subject 01, while fully controlled, multi-seed architecture and visual-feature comparisons remain planned for Phase 3.

Specifically, the completed Phase 1/2 work delivers:
1. **Verified Concept-Disjoint Dataset & Split Accounting:** Full reconciliation of Subject 01 (`83,064` total epochs across `ses-01..ses-04`), confirming `0` overlapping concepts between the `1,654` train+val concepts (`15,710` train images / `63,480` trials and `830` concept-held-out val images / `3,360` trials under `seed=42`) and the `200` test concepts (`16,224` trials).
2. **Protocol-Separated Retrieval Evaluation:** Explicit separation of retrieval regimes on the 200-image candidate gallery (`0.5%` chance R@1) for **within-subject, concept-held-out, zero-shot image retrieval**:
   * *Option C (`b32q_linear_head_s42`, Conformer ep. 29, all-repeats signal-averaged):* Step 3 reference `26.00%` R@1 / `58.00%` R@5 / `75.00%` R@10 (Median Rank `4.0`, MRR `0.4132`, MeanCos `0.2668`); local runtime verification on `test_eeg.npy` `26.50%` R@1 / `58.50%` R@5 / `75.00%` R@10 (Median Rank `4.0`, MRR `0.4161`, MeanCos `0.2668`).
   * *v3 (`gnn_conformer_s42`, ep. 42, all-repeats signal-averaged):* `27.00%` R@1 / `56.00%` R@5 / `72.00%` R@10 (Median Rank `4.0`, MRR `0.4146`), alongside single-trial $k=1$ (`4.25%` R@1 across 10 random draws) and embedding-averaged (`22.00%` R@1) benchmarks.
3. **Engineering Validation & Preprocessing Boundary Clarity:**
   * **Offline Training / Dataset Preprocessing (`src/data/preprocessing.py`):** Converts raw continuous EEG (`1000 Hz`) via 63-channel canonicalization, 50 Hz zero-phase FIR notch filtering, 0.5–40.0 Hz band-pass filtering, anti-aliased resampling to `250 Hz`, `[-0.1, +0.8)` s (`225`-sample) epoching, baseline correction, per-trial channel z-scoring, and session-wise MVNN whitening.
   * **Deployed Inference Upload Interface (`app.py`, `src/inference/eeg_input.py`):** Accepts **already-preprocessed** `.npy` EEG epochs of shape `(63, 225)` (or `(225, 63)` / 3-D trial stacks averaged prior to whitening), applies session MVNN whitening (`ses-01` reference by default for uploads), and computes cosine similarity against precomputed gallery features. It does **not** ingest raw continuous `.vhdr`/`.edf` recordings or execute raw filtering/resampling in the web UI.
   * **Deployment Consistency Fix (`03e24ef`):** Resolved an earlier checkpoint/MVNN mismatch (where an unverified `shrinkage=0.05` `.npz` degraded `gnn_conformer_s42` from `27.0%` to `23.5%` R@1 in offline insights) by pairing `b32q_linear_head_s42` with its exact `ckpt["mvnn"]` matrices (`shrinkage=-1.0`) and `b32q` gallery embeddings. (The `shrinkage=0.05` vs. `auto` difference is documented strictly as an engineering consistency fix, not a controlled scientific ablation.)

---

## 4. Preliminary & Reported Observations (Not Yet Causally Proven)

1. **Architecture Comparison (`EEGConformer` vs. `GNNConformer`):** Existing runs (`b32q_linear_head_s42` vs. `gnn_conformer_s42`) differ in best checkpoint epoch (`29` vs. `42`), encoder dropout (`0.4` vs. `0.5`), pooling (`AttentionPool1d` vs. mean pooling), and training configurations. Attributing performance differences specifically to the spatial `GATv2Conv` module requires Phase 3 controlled runs.
2. **Visual Feature & Head Ablations:** Preliminary runs motivate concatenating `ViT-B-32` and `DINOv2-ViT-S/14`, but isolating `CLIP-only` vs. `DINOv2-only` vs. `CLIP+DINOv2`, `QuickGELU` vs. `GELU`, and `linear` vs. `mlp` image heads under matched seeds remains incomplete.
3. **Single-Seed Variance:** Current runs use `seed=42` (`n_seeds = 1`); multi-seed confidence intervals are not yet established.
4. **Step 3 Reference (`26.00%`) vs. Local Runtime (`26.50%`) 1-Image Shift:** Both use deterministic all-repeat signal averaging with identical `MeanCos = 0.2668` and `Median Rank = 4.0`. Minor `float32` export differences between local `data/test_eeg.npy` and Kaggle `processed_wide` are the **reported explanation** for the 1-image rank shift, not an independently proven experiment.

---

## 5. Explicit Non-Claims

NeuroVision explicitly does **not** claim:
1. **State-of-the-Art (SOTA) Performance:** No claim of surpassing published SOTA EEG-to-image retrieval methods is made; comparisons are internal to Subject 01 configurations.
2. **Cross-Subject Generalization:** All training, validation, test, and MVNN parameters belong to Subject 01 (`sub-01`). "Zero-shot" refers strictly to unseen test image concepts within Subject 01, not unseen participants.
3. **Unrestricted Mind Reading or Open-World Image Reconstruction:** Decoding is formulated as closed-set retrieval over a `200`-image candidate gallery under controlled visual presentation.
4. **Clinical or Diagnostic Readiness:** The system is an academic research prototype with no clinical validation.