
# PHASE1_AUDIT.md — NeuroVision Evidence & Codebase Audit

**Objective:** Independently verify repository state, checkpoints (v1/v2/v3), dataset counts, live-app metric reconciliation, and preprocessing/architecture code against `NeuroVision_IEEE_Report_v2.docx` before Phase 2 (literature/novelty) and Phase 3 (experiments).

**Files Inspected (Read-Only):**

* Git state & full file inventories of `repo_master` (`nikshithreddy-arch/NeuroVesion_1`, `master`, commit `83e1bd2`) and `repo` (`sarampallivamshith7-wq/neurovision`, `main`, commit `b42c1f3`)


* Checkpoints: `incoming/checkpoint/gnn_conformer_s42_best.pt`, `repo_master/artifacts/best.pt`, `repo/artifacts/best.pt`, `repo/artifacts/best_old_backup.pt`, and GitHub Release `v1.0-assets/neurovision_assets.zip`


* Metrics & metadata: `gnn_conformer_s42/test_metrics.json`, `history.csv`, `runs.csv`, `summary.csv`, `repo_master/artifacts/test_metrics_signal_averaged.json`, `artifacts_backup_original/test_metrics_signal_averaged.json`, `artifacts_backup_repro22/test_metrics_signal_averaged.json`, `insights_rank_table.csv`, `test_trial_image_mapping.csv`, `benchmark_lite.npz`, `gallery_features.npz`, `mvnn_whitening.npz`, and `incoming/results/emb/{b32q,h14}/cache_info.json`


* YAML configs: `phase1.yaml`, `phase1_repro.yaml`, `repro_cpu.yaml`, and `configs/ablations/step1`–`step4`


* Source code: `app.py`, `src/data/{channels,preprocessing,mvnn}.py`, `src/models/{__init__,aligner,eeg_encoder,eeg_conformer,eegnet_encoder,projection_head,spatial_gnn,subject_adversary}.py`, `src/vision/image_projection.py`, and `src/inference/{eeg_input,pipeline,insights}.py`



---

## 1. Repository & Artifact Inventory

* **Active deployment repo (`repo_master`):** `nikshithreddy-arch/NeuroVesion_1`, branch `master` at commit `83e1bd2` (*"Cap OpenMP threads and thumbnail cache to reduce Streamlit Cloud RAM"*); working research branch `research-audit` created without modifying `master`.


* **Collaborator prototype repo (`repo`):** `sarampallivamshith7-wq/neurovision`, branch `main` at commit `b42c1f3` (*"Initial NeuroVision prototype"*); not interchangeable with `repo_master`, though its `artifacts/best.pt` is already the v3 `gnn_conformer_s42` checkpoint.


* **GitHub Release `v1.0-assets` (`neurovision_assets.zip`):** 83.18 MB, 407 files. All seven non-thumbnail assets (`artifacts/best.pt`, `gallery_features.npz`, `mvnn_whitening.npz`, `data/benchmark_lite.npz`, `sample_eeg.npy`, `sample_sailboat_avg.npy`, `test_trial_image_mapping.csv`) match `repo_master/` with identical SHA-256 hashes.


* **Missing local artifacts:** Neither the v2 `final` (epoch 44) `.pt` checkpoint nor `train_meta.csv` exists under `~/codes/projects` or `/mnt/c/things_eeg2`.



---

## 2. Checkpoint Audits (v1, v2, v3)

| Field | v1 Conformer (`best_old_backup.pt`) | v2 Conformer (`final`, ep. 44) | v3 GNN-Conformer (`gnn_conformer_s42_best.pt`) |
| --- | --- | --- | --- |
| **Binary Verified?** | Yes (`20.33 MB`, SHA `4ccf373e9fcb`) | **No** — `.pt` file not present locally or in `v1.0-assets` | Yes (`17.49 MB`, SHA `ea728a6350b3`; identical in `incoming/`, `repo/`, `repo_master/`, and `v1.0-assets`) |
| **Best Epoch / Val MRR** | Epoch 14 / `0.0628` | Epoch 44 / **Unverified** | Epoch 42 (early-stopped ep. 57, `105.24 min`) / `0.1249` |
| **Seed & Val Split** | `seed=42` / `val_fraction=0.05` (image split) | **Unverified** | `seed=42` / `val_split=concept` (`830` val images, `3,360` trials) |
| **EEG Encoder** | `conformer` (`d=256`, depth 4, 8 heads, dropout `0.4`, depthwise spatial) | Conformer (`SPATIAL_DEPTHWISE=True` in JSON; dropout/depth unverified) | `gnn_conformer` (GATv2, `k=6`, `node_dim=16`, 2 layers, 4 heads + Conformer `d=256`, depth 4, 8 heads, dropout `0.5`) |
| **Image Head & CLIP Cache** | 2-layer MLP (`896→1024→512`, `1,445,120` params); plain GELU CLIP | **Unverified** in `.pt` (cannot confirm linear vs. MLP or GELU vs. QuickGELU) | Linear (`LN(896)→Linear(896,512)`, `461,056` params); `b32q` QuickGELU CLIP (`clip_force_quick_gelu=true`) |
| **Exact Parameter Count** | `5,321,233` trainable (`5,321,315` `state_dict` elems: `+1` frozen `logit_scale`, `+81` BN buffers) | **Unverified** | **`4,552,528` trainable** (`3,565,136` encoder + `526,336` EEG head + `461,056` img head); **`4,552,562` `state_dict` elems** (`+1` frozen `logit_scale`, `+33` BN buffers) |
| **Augmentation / Optim** | `bs=256`, `lr=1e-4`, `wd=0.003`, `τ=0.07`, noise `0.015`, shift `±12`, ch-drop `0.2` | Switches only (`USE_MVNN`, `TRAIN_AVG_PROB=0.5`, `MAX_K=4`, `LABEL_SMOOTHING=0.1`, `AUGMENT_EEG`, `LEARNABLE_TEMPERATURE=False`) | `bs=256`, `lr=1e-4`, `wd=0.003`, `τ=0.07` fixed, `label_smoothing=0.1`, noise `0.05`, shift `±25`, ch-drop `0.5` (`frac=0.1`) |
| **Verified All-Repeats Signal-Avg** | `16.0% / 43.0% / 60.0%` (Med `6.0`, MRR `0.2979`) | `25.5% / 53.5% / 72.5%` (Med `5.0`, MRR `0.3901`) | `27.0% / 56.0% / 72.0%` (Med `4.0`, MRR `0.4146`) |
| **Verified Single-Trial ($k=1$, 10 draws)** | `3.20% / 14.30% / 24.80%` (Med `34.2`) | `5.00% / 15.30% / 23.95%` (Med `32.3`) | `4.25% / 15.70% / 26.55%` (Med `29.5`) |
| **Other Verified Protocols** | Full $k$-curve (`1,2,5,10,20,40`) in `artifacts_backup_original` | Full $k$-curve (`1,2,5,10,20,40`) in `repo_master/artifacts/test_metrics_signal_averaged.json` | All `16,224` trials: `5.34% / 17.76% / 27.85%` (Med `28.0`); Emb-avg (`e2i`): `22.0% / 54.5% / 67.5%` (Med `5.0`, MRR `0.3696`); Full $k$-curve

 |

**Resolved Discrepancies:**

* The v3 parameter discrepancy (`4,552,528` vs. `4,552,562`) is fully explained: `4,552,528` is trainable weights (excluding frozen `logit_scale` + 33 BatchNorm buffers), while `4,552,562` is total `state_dict` elements.


* The earlier handover mislabeled v1's `16.0% / 43.0% / 60.0%` as single-trial; `artifacts_backup_original/test_metrics_signal_averaged.json` confirms `16.0%` is **all-repeats signal-averaged** and `3.2%` is single-trial ($k=1$).


* `repo_master/artifacts_backup_repro22/test_metrics_signal_averaged.json` also records an intermediate reproduction run (`repro_s42`, epoch 15, `22.0% / 46.0% / 56.5%`, Med `7.0`).


* Step 4 contains only **1 seed** (`seed=42`) for `gnn_conformer`; `summary.csv` confirms `n_seeds = 1` (`std = NaN`). No multi-seed comparison exists yet.



---

## 3. Live App & Metric Mismatch Reconciliation (Critical Finding)

The live Streamlit Cloud deployment (`app.py` + `v1.0-assets`) combines **three mismatched artifacts**:

1. **Wrong model claim vs. actual deployed weights:** `NeuroVision_IEEE_Report_v2.docx` and `app.py` (L537, L585, L694) state that the deployed app runs the **v2 EEG Conformer (epoch 44)**, and `app.py` (L45, L120–132) reads the Overview metrics from `artifacts/test_metrics_signal_averaged.json` (`run_name="final"`, epoch 44, `25.5% / 53.5% / 72.5%`, Med `5.0`). In reality, `artifacts/best.pt` in both `repo_master` and GitHub Release `v1.0-assets` is **`gnn_conformer_s42` (epoch 42, SHA `ea728a6350b3`)**.


2. **Mismatched MVNN whitening matrices:** `src/inference/pipeline.py` (L46–50) loads `artifacts/mvnn_whitening.npz` (`sha=b2faed7b384c`) rather than `ckpt["mvnn"]`. That `.npz` file was computed with fixed **`shrinkage=0.05`** (not Ledoit–Wolf `"auto"`), and differs from `best.pt["mvnn"]` by a maximum absolute difference of **`2.53` (`ses-01`), `2.68` (`ses-02`), `2.62` (`ses-03`), and `2.27` (`ses-04`)**.


3. **Exact cause of the `23.5%` `insights_rank_table.csv` numbers:** Running `repo_master/artifacts/best.pt` (`gnn_conformer_s42`) directly against `repo_master/artifacts/gallery_features.npz` and `repo_master/data/benchmark_lite.npz["avg_whitened"]` reproduced `insights_rank_table.csv` with **200/200 exact rank matches** and max `true_score` difference **`2.38e-07`**:
* `R@1 = 23.50%`, `R@5 = 53.50%`, `R@10 = 68.00%`, `Med = 4.00`, `Mean = 12.15`, `MRR = 0.3854`.


* The drop from `gnn_conformer_s42`'s verified Kaggle score (`27.0% / 56.0% / 72.0%`, MRR `0.4146`) to `23.5% / 53.5% / 68.0%` (MRR `0.3854`) is caused by evaluating `gnn_conformer_s42` on `avg_whitened` epochs generated with the mismatched `shrinkage=0.05` MVNN matrices (and potentially a non-`b32q` `gallery_features.npz`, whose CLIP activation flag is not stored inside the `.npz` file).





---

## 4. Dataset Split Audit

* **Test set (`repo_master/data/test_trial_image_mapping.csv`) — Verified:**
* `16,224` total epochs (`4,056` per session across `ses-01..ses-04`), all `image_exists=True`.
* `200` unique images (`image_filename`, `test_img_number`) and `200` unique concepts (`image_concept`).
* Repeats per image: **`min = 80`**, **`max = 84`**, **`mean = 81.12`**, exact histogram `{80: 54, 81: 84, 82: 47, 83: 14, 84: 1}`.




* **Validation set (`gnn_conformer_s42/history.csv`) — Partially verified:**
* Confirms `val_n_images = 830` and `val_n_trials = 3,360` across all 57 epochs under `val_split = concept`.




* **Training set (`train_meta.csv`) — Unresolved locally:**
* `train_meta.csv` is not present on this machine (originally on Kaggle `/tmp/nv_data/processed_wide`). Therefore, the exact per-image repeat distribution explaining why `63,480 + 3,360 = 66,840` exceeds `16,540 × 4 = 66,160` by 680 trials, and a programmatic train/val/test zero-concept-overlap check, remain **unverified until `train_meta.csv` is inspected on Kaggle**.





---

## 5. Code-Level Preprocessing, MVNN & Architecture Audit

* **Preprocessing order (`src/data/preprocessing.py`):**
1. `canonicalize_channels` (L25–48, invoked at L87): case-insensitive match, rename, and strict reorder to `EXPECTED_63_CHANNELS` (`src/data/channels.py`).
2. 50 Hz zero-phase FIR notch filter at 1000 Hz (L89–98). *(Minor docstring bug at L5–6 lists band-pass before notch; code runs notch first.)*
3. 0.5–40.0 Hz zero-phase Hamming `firwin` FIR band-pass filter at 1000 Hz (L100–110).
4. Anti-aliased MNE resampling `1000 Hz → 250 Hz` (L112–114).
5. Epoching `[-0.1, +0.8)` s = 225 samples (L170–191), baseline subtraction `[-0.1, 0.0)` s (L193–197), and trial-wise per-channel z-scoring (`std < 1e-8 -> 1.0`, L200–205) which algebraically overrides the baseline mean offset.




* **MVNN (`src/data/mvnn.py`):** Analytical Ledoit–Wolf shrinkage (L26–37), epoch-averaged covariance (L53–75), symmetric `eigh` inverse square root (L78–84), training-only `trial_mask` subsampled with `seed=0` up to 3,000 epochs/session (L96–145).
* **Model factory & architectures (`src/models/`):**
* `build_model` (`aligner.py` L52–82) and `build_eeg_encoder` (`eeg_encoder.py` L23–82) cleanly instantiate `eegnet`, `conformer`, and `gnn_conformer` directly from checkpoint config (the earlier factory issue is resolved in `repo_master`).
* `EEGConformerEncoder` (`eeg_conformer.py` L49–96): 2-D temporal conv + depthwise spatial conv (`groups=40`) → BN → ELU → AvgPool2d `(1,25)` stride `(1,5)` → Dropout → `1×1` conv to `d_model=256` → 4-layer pre-norm `TemporalTransformer` (`8` heads, `ff_mult=4`, GELU, truncated-normal pos embed) → `AttentionPool1d` → `fc(256→512)`.
* `GNNConformerEncoder` (`spatial_gnn.py` L139–226): BIDS `electrodes.tsv` with MNE `standard_1005` fallback (L31–59); undirected unweighted $k=6$ Euclidean kNN graph with no stored self-loops (L62–81, non-persistent buffer L105); shared per-electrode `Conv1d(1→16, k=25, pad=12, bias=False) → BN → ELU → AvgPool1d(15, 5)` (L181–186); 2-layer `GATv2Conv` with `dropout=min(dropout, 0.2)` (L197) + residual + LayerNorm (L135); flatten `1008 → LN → Linear(1008,256) → Dropout(0.5)` (L200–204) → 4-layer `TemporalTransformer` → **mean pooling** (`tokens.mean(dim=1)`, L226) → `fc(256→512)`.
* `EEGProjectionHead` (`projection_head.py` L12–37): always 2-layer MLP (`LN(512) → Linear(512,512) → GELU → Dropout(0.1) → Linear(512,512) → L2 norm`).
* `ImageProjectionHead` (`src/vision/image_projection.py` L13–52): supports `head="mlp"` (`LN → Linear(in,1024) → GELU → Dropout(0.2) → Linear(1024,512) → L2`) or `head="linear"` (`LN → Linear(in,512) → L2`), and `features ∈ {"both", "clip", "dino"}`.




* **Inference & upload constraints (`src/inference/eeg_input.py`, `pipeline.py`, `app.py`):**
* `.npy` only (`allow_pickle=False`), shapes `(63,225)`, `(225,63)`, or 3-D trial stacks averaged before whitening; rejects NaN/Inf/flat signals; no filtering/resampling/z-scoring at upload time; defaults to `ses-01` reference whitening matrix with explicit UI label.


* `app.py` sets `OMP/MKL/OPENBLAS_NUM_THREADS=1` (L20–22), uses `@st.cache_resource` for model/MVNN/gallery (L103–116) and `@st.cache_data(max_entries=60, ttl=600)` for thumbnails (L143–147).





---

## 6. Unresolved Questions & Required Actions Before Phase 2/3

1. **Fix or accurately document the live app artifact mismatch (Deployment decision):** Right now Streamlit Cloud runs `gnn_conformer_s42` (`best.pt`) with mismatched `shrinkage=0.05` `mvnn_whitening.npz` (`23.5%` R@1) while displaying v2 Conformer (`25.5%`) in Overview and "EEG Conformer" in the UI copy. Before publishing or screenshotting Figs. 6/10/11, rebuild `mvnn_whitening.npz` from `best.pt["mvnn"]`, verify `gallery_features.npz` matches `b32q` QuickGELU, regenerate `benchmark_lite.npz` + `insights_rank_table.csv` (which should match `27.0%` R@1), and update `test_metrics_signal_averaged.json` + `app.py` copy—**or** restore an actual v2 Conformer checkpoint if you still have it on Kaggle.


2. **Check Kaggle for two missing files (takes 2 minutes):**
* `train_meta.csv` (from your Kaggle `processed_wide` dataset) to verify the `66,840` train+val repeat histogram and zero concept overlap.
* Any saved Step 1 / Step 2 / Step 3 / Step 3b Kaggle outputs (since comments in `step2_vision.yaml`, `step3_regularization.yaml`, and `step3b_confirm.yaml` record earlier seed-42 runs, including `b32q_linear_head` at `26.0% / 58.0% / 75.0%`).




3. **Manuscript factual edits logged for Phase 5:** Update the "deployed v2 vs. experimental v3" framing to match whatever checkpoint is actually shipped after Action 1; fix the MVNN citation (`[9]`/`[25]`), add Brody et al. (ICLR 2022) for GATv2, update Takagi & Nishimoto to CVPR DOI `10.1109/CVPR52729.2023.01389`, verify `cbheeemreddy373@gmail.com`, and collect student ORCIDs.



---
---

## 7. Phase 1 Closure Addendum (`03e24ef`) - Metadata Recovery, Option C Sync & Merge

**Updated Baseline:** `repo_master` branch `master` at commit `03e24ef` (fast-forwarded from `83e1bd2` via `deployment-step3-s42`); local Streamlit app verified on `master`; `origin/master` push and GitHub Release `v1.0-assets` update still pending.

### 7.1 Training Metadata & Split Gap Resolved (Completed Audit)
Auditing `train_metadata.csv` from `neurovision-things-eeg2-sub01-training-final` alongside `test_trial_image_mapping.csv` closed the earlier `train_meta.csv` gap:
- **Train + Validation Partition:** `66,840` epochs (`16,710` per session across `ses-01..ses-04`), `16,540` unique images, `1,654` unique concepts, `0` concept overlap with the `200` test concepts.
- **Exact Repeat Histogram (`min=4`, `max=6`, `mean=4.0411`, `median=4.0`):** `15,866 x 4 = 63,464` + `668 x 5 = 3,340` + `6 x 6 = 36` = `66,840` trials (`+680` above `16,540 x 4 = 66,160`).
- **Seed-42 Concept Split (`val_split=concept`):** `15,710` training images (`63,480` trials) and `830` validation images (`3,360` trials), totaling `16,540` images and `66,840` trials.
- **Test Partition:** `16,224` epochs (`4,056` per session across `ses-01..ses-04`), `200` unique images, `200` unique concepts, repeats `80..84` (`mean=81.12`).

### 7.2 Option C (`b32q_linear_head_s42`) Synchronization & Merge (`03e24ef`)
- **Checkpoint & Visual Features:** `artifacts/best.pt` is Conformer epoch `29` (`b32q_linear_head_s42`, `val_mrr=0.13363079726696014`, `4,337,251` `state_dict` elements / `4,337,169` trainable parameters excluding `81` BN buffers and `1` `logit_scale`), paired with `b32q` (`ViT-B-32` OpenAI QuickGELU + `dinov2_vits14`) gallery features.
- **MVNN & Code Fixes:** `mvnn_whitening.npz` (`shrinkage=-1.0`) matches `ckpt["mvnn"]` with `0.000000e+00` max abs diff across `ses-01..ses-04`; normalized session-key lookups in `app.py` and `src/inference/insights.py`, fixed the `rows` slice index in `app.py`'s `render_evaluation_tab` `else:` branch, and updated UI model labels.
- **Regenerated Runtime Artifacts & Protocol Distinction:** Rebuilt `data/benchmark_lite.npz` (`200 x 63 x 225` `avg_whitened`, `800 x 63 x 225` `sample_eeg`) and `artifacts/insights_rank_table.csv` (`200` rows). Local runtime evaluation yields `R@1 = 26.50%`, `R@5 = 58.50%`, `R@10 = 75.00%`, `Median Rank = 4.0`, `Mean Rank = 9.9550`, `MRR = 0.4161`, `MeanCos = 0.2668`, vs. Step 3 reference `test_metrics.json` (`R@1 = 26.00%`, `R@5 = 58.00%`, `R@10 = 75.00%`, `Median Rank = 4.0`, `Mean Rank = 9.9950`, `MRR = 0.4132`, `MeanCos = 0.2668`). Both sets are preserved separately; a `float32` numerical precision difference between local `test_eeg.npy` and Kaggle `processed_wide` is the **reported explanation** for the 1-image shift rather than an independently proven ablation.
- **Verified SHA-256 Checksums (`03e24ef`):**
  - `artifacts/best.pt` (`16.67 MB`): `8d2fd2c1927610ba952938151d6c66bb2701ce2e9feb2a6a1dfd12d529769cd3`
  - `artifacts/mvnn_whitening.npz` (`0.06 MB`): `870fb930c5923b24fa079006a71ebdcc3913796c387c7da21002bed98c66d30e`
  - `artifacts/gallery_features.npz` (`0.70 MB`): `24ac4b91c80602bff23f408736dfeccdaf1e8bf5de268e6fb239988e347ec784`
  - `artifacts/test_metrics_signal_averaged.json`: `08713c0d17db1017987dfb4abb0369d1411354e99104c9c2c43d80e05f0db470`
  - `artifacts/insights_rank_table.csv` (`0.02 MB`): `d870c4479a96d1c5c51a515f61ae83841a488b4a08f2745c3714c28642076d39`
  - `data/benchmark_lite.npz` (`54.13 MB`): `69efc65725e720ea234d0abd02065e45440d7c8295de90c5e68d6dbec8569e67`
- **Remaining Rollout Steps (Pending):** Back up existing `v1.0-assets` files locally, push `03e24ef` to `origin/master`, and upload + verify SHA-256 hashes of the six Option C files on GitHub Release `v1.0-assets`.
