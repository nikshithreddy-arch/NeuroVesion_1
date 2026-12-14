# `PHASE3_EXPERIMENT_PLAN.md` — Controlled Multi-Seed Ablation & Evaluation Plan

**Project:** NeuroVision (**Within-subject, concept-held-out, zero-shot image retrieval** on THINGS-EEG2, Subject 01)  
**Baseline Code & Deployment Commit:** `repo_master` `master` (`03e24ef`)  
**Status:** Proposed / Not Yet Executed  

---

## 1. Central Research Question & Research Hierarchy

### 1.1 Central Research Question
> *On a concept-held-out THINGS-EEG2 benchmark for Subject 01 (`1,654` train+val concepts vs. `200` disjoint test concepts), how do EEG encoder architecture and visual target representation—alongside supporting ablations on image projection-head capacity and MVNN whitening—affect within-subject, zero-shot EEG-to-image retrieval under signal-averaged, single-trial, and embedding-averaged evaluation?*

### 1.2 Primary vs. Secondary Research Factors
To keep the experimental narrative focused and defensible:
* **Primary Research Factors (Main Paper Experiments):**
  1. **EEG Encoder Architecture Family** (Block A: `EEGNet` vs. `EEGConformer` vs. `GNNConformer`)
  2. **Visual Target Representation** (Block B: `CLIP-only` vs. `DINOv2-only` vs. `CLIP + DINOv2` concatenation)
* **Supporting Sensitivity Ablations (Secondary Experiments):**
  3. **Image Projection-Head Capacity** (Block C: `linear` vs. `2-layer MLP`)
  4. **Spatial Covariance Whitening (MVNN)** (Block D: Ledoit–Wolf `"auto"` vs. fixed `shrinkage=0.05` vs. identity / no whitening)
* **Evaluation Axes (Not Training Ablations):**
  * **All-repeats signal-averaged retrieval** (`200` queries against the fixed `200`-image gallery) is designated as the **primary comparison protocol**.
  * **Single-trial retrieval ($k=1$, 10 draws)**, **repeat-scaling curves ($k \in \{1, 2, 5, 10, 20, 40\}$)**, and **all-repeats embedding-averaged retrieval (`e2i`)** are reported as **secondary analyses**.

---

## 2. Experimental Design Principles & Test-Set Governance

1. **One-Factor-at-a-Time Isolation:** Each ablation block varies **only one experimental factor** relative to the shared anchor configuration (`C0`), eliminating the confounding recipe differences identified in `PHASE1_AUDIT.md`. (Note: existing Step 3 Option C `b32q_linear_head_s42` and v3 `gnn_conformer_s42` checkpoints are *not* substituted into Phase 3 tables because their training schedules/hyperparameters differ from the unified Phase 3 anchor.)
2. **Multi-Seed Statistical Reporting:** Every unique configuration is trained across $n = 3$ **fixed random seeds** ($\text{seed} \in \{42, 123, 2026\}$) using the exact same concept-disjoint validation split (`val_split=concept`, `val_fraction=0.05`, `830` validation images / `3,360` trials; `15,710` training images / `63,480` trials) so all runs share identical validation targets while varying parameter initialization, batch shuffling, and data augmentation.
3. **Test-Set Protection & Transparency:**
   * All checkpoint selection (`best.pt`) and hyperparameter/pilot verification rely strictly on **validation MRR (`val_mrr`)** on the `830`-concept validation split.
   * Configurations and evaluation scripts are frozen *before* running test evaluation. No configuration choices may be adjusted based on test scores.
   * Because earlier Phase 1/2 prototypes were evaluated on the `200`-image Subject 01 test gallery (`16,224` epochs, `80..84` repeats/image), the manuscript and mentor report will explicitly describe it as a **fixed, previously inspected benchmark** rather than an untouched external holdout.
4. **Shared Anchor Hyperparameters (`C0`):**
   * **Input & Preprocessing:** Canonical `63` EEG channels, `50 Hz` zero-phase FIR notch + `0.5–40.0 Hz` band-pass filter, `250 Hz` (`[-0.1, +0.8)` s = `225` samples), trial-wise per-channel z-scoring, session-wise Ledoit–Wolf `"auto"` MVNN (`shrinkage=-1.0`) fit strictly on training trials (`seed=0`, up to `3,000` epochs/session).
   * **EEG Encoder Anchor:** `EEGConformerEncoder` ($d_{\text{model}}=256$, depth $4$, $8$ heads, `AttentionPool1d`, dropout $0.4$) $\rightarrow$ `EEGProjectionHead` (`LayerNorm(512) -> Linear(512,512) -> GELU -> Dropout(0.1) -> Linear(512,512) -> L2Norm`).
   * **Visual Target Anchor:** Concatenated `ViT-B-32` (`512`-D, `clip_force_quick_gelu=true`) + `dinov2_vits14` (`384`-D) = `896`-D, projected via `LayerNorm(896) -> Linear(896, 512) -> L2Norm`.
   * **Optimization & Augmentation:** Batch size `256`, AdamW (`lr=1e-4`, `weight_decay=0.003`), fixed temperature $\tau = 0.07$, `label_smoothing=0.1`, `train_avg_prob=0.5` (`max_k=4`), EEG augmentation (Gaussian noise $\sigma=0.05$, temporal shift $\pm 25$ samples, channel dropout $p=0.5$, `frac=0.1`), early stopping on `val_mrr` (patience `15`, max `60` epochs).

---

## 3. Controlled Ablation Matrix (Exact 24-Run Accounting)

Because `C0` is shared as the anchor across all four blocks, the matrix comprises **8 unique configurations** $\times$ **3 seeds** (`42`, `123`, `2026`) = **24 total training runs**:
* **Shared anchor (`C0`):** `1` configuration $\times$ `3` seeds = **`3` runs** (counted once in the overall total).
* **Additional ablation configurations (`A1, A3, B1, B2, C2, D2, D3`):** `7` configurations $\times$ `3` seeds = **`21` additional runs**.
* **Total Phase 3 training workload:** `3 + 21` = **`24` unique training runs**.

| Unique Config ID | Blocks Served | Factor Varied vs. `C0` | Seeds | Runs |
|---|---|---|---|---:|
| **`C0`** | `A2 / B3 / C1 / D1` | Shared Anchor (`Conformer + CLIP/DINOv2 + Linear Head + LW-MVNN`) | `42, 123, 2026` | `3` |
| **`A1`** | Block A (Primary) | Encoder Family: `EEGNet` | `42, 123, 2026` | `3` |
| **`A3`** | Block A (Primary) | Encoder Family: `GNNConformer` (3-D $k=6$ `GATv2` + temporal Conformer) | `42, 123, 2026` | `3` |
| **`B1`** | Block B (Primary) | Visual Target: `CLIP-only` (`ViT-B-32` QuickGELU, `512`-D) | `42, 123, 2026` | `3` |
| **`B2`** | Block B (Primary) | Visual Target: `DINOv2-only` (`dinov2_vits14`, `384`-D) | `42, 123, 2026` | `3` |
| **`C2`** | Block C (Supporting) | Image Projection Head: `2-layer MLP` (`896 -> 1024 -> 512`) | `42, 123, 2026` | `3` |
| **`D2`** | Block D (Supporting) | MVNN Whitening: Fixed `shrinkage = 0.05` | `42, 123, 2026` | `3` |
| **`D3`** | Block D (Supporting) | MVNN Whitening: Disabled / Identity ($W_s = I_{63}$) | `42, 123, 2026` | `3` |
| **Total Unique** | **All Blocks (A–D)** | **8 unique configurations (7 variations + 1 shared anchor)** | **3 seeds each** | **`24`** |

*(Per-block run counts including the shared anchor `C0`: Block A = `9` runs, Block B = `9` runs, Block C = `6` runs, Block D = `9` runs; deduplicated total = **`24` runs**.)*

### 3.1 Block A — EEG Encoder Architecture Family (Primary)
*Holds visual features (`b32q` CLIP+DINOv2), linear image head, Ledoit–Wolf MVNN, and optimization fixed.*

| Run ID | `encoder_type` | Specification & Scope of Comparison |
|---|---|---|
| **A1** | `eegnet` | Compact temporal + depthwise spatial + separable conv (`F1=16, D=2, F2=32`, dropout `0.4`) $\rightarrow$ `fc(512)` $\rightarrow$ `EEGProjectionHead(512)`. |
| **A2 (`C0`)** | `conformer` | 2-D temporal conv + depthwise spatial conv (`groups=40`) $\rightarrow$ 4-layer pre-norm `TemporalTransformer` ($d=256$, 8 heads) $\rightarrow$ `AttentionPool1d` $\rightarrow$ `fc(512)` $\rightarrow$ `EEGProjectionHead(512)`. |
| **A3** | `gnn_conformer` | Per-electrode `Conv1d(1→16)` + 2-layer `GATv2Conv` on 3-D BIDS/10-05 $k=6$ electrode graph $\rightarrow$ 4-layer pre-norm `TemporalTransformer` ($d=256$, 8 heads) $\rightarrow$ temporal pooling $\rightarrow$ `fc(512)` $\rightarrow$ `EEGProjectionHead(512)`. |

* **Interpretation Constraint:** Because `EEGNet`, `EEGConformer`, and `GNNConformer` differ in their spatiotemporal stems, electrode aggregation, and (in current code) temporal pooling (`AttentionPool1d` vs. mean pooling), Block A is explicitly framed as a **comparison of EEG encoder architecture families under matched training conditions**—not an isolated causal proof of `GATv2Conv` alone. (Where code permits, pooling parity will be verified during the readiness audit.)

### 3.2 Block B — Visual Target Representation (Primary)
*Holds EEG encoder (`C0` Conformer), projection head structure (`LayerNorm(in_dim) -> Linear(in_dim, 512) -> L2Norm`), Ledoit–Wolf MVNN, and optimization fixed.*

| Run ID | `features` | Input Dim | Hypothesis Tested |
|---|---|---|---|
| **B1** | `clip` (`ViT-B-32`, QuickGELU) | `512` | Vision-language semantic supervision alone. |
| **B2** | `dino` (`dinov2_vits14`) | `384` | Self-supervised fine-grained structural visual supervision alone. |
| **B3 (`C0`)** | `both` (`ViT-B-32` QuickGELU + `dinov2_vits14`) | `896` | Whether concatenating CLIP and DINOv2 embeddings improves retrieval over each individual visual backbone. |

### 3.3 Block C — Image Projection-Head Capacity (Supporting)
*Holds EEG encoder (`C0` Conformer), visual features (`b32q` CLIP+DINOv2), Ledoit–Wolf MVNN, and optimization fixed.*

| Run ID | `image_head` | Architecture & Parameter Count | Hypothesis Tested |
|---|---|---|---|
| **C1 (`C0`)** | `linear` | `LayerNorm(896) -> Linear(896, 512) -> L2Norm` (`461,056` params) | Low-capacity linear target projection (reduces overfitting to `1,654` training concepts). |
| **C2** | `mlp` | `LayerNorm(896) -> Linear(896, 1024) -> GELU -> Dropout(0.2) -> Linear(1024, 512) -> L2Norm` (`1,445,120` params) | Whether nonlinear target projection capacity improves or overfits concept-held-out retrieval. |

### 3.4 Block D — MVNN Whitening Sensitivity (Supporting)
*Holds EEG encoder (`C0` Conformer), visual features (`b32q`), linear image head, and optimization fixed.*

| Run ID | MVNN Configuration | Shrinkage Setting | Protocol & Hypothesis Tested |
|---|---|---|---|
| **D1 (`C0`)** | Session MVNN (Ledoit–Wolf) | `shrinkage = -1.0` (`"auto"`) | Analytical Ledoit–Wolf shrinkage per session (`ses-01..ses-04`) applied consistently in training and evaluation. |
| **D2** | Session MVNN (Fixed shrinkage) | `shrinkage = 0.05` | Controlled test of fixed `0.05` shrinkage (motivating note: `0.05` surfaced during Phase 1 artifact auditing as an engineering mismatch, not a prior scientific claim). |
| **D3** | No MVNN whitening | Identity ($W_s = I_{63}$) | MVNN disabled consistently across **both** training and evaluation to isolate the net value of spatial covariance whitening over trial-wise channel z-scoring. |

---

## 4. Pre-Run Implementation & Compatibility Checks

Before executing any GPU training runs, a readiness audit (`PHASE3_IMPLEMENTATION_READINESS_AUDIT.md`) against commit `03e24ef` must confirm:
1. **Architecture Input/Output Compatibility:** `eegnet`, `conformer`, and `gnn_conformer` all accept `(batch, 63, 225)` `float32` tensors, output L2-normalized `(batch, 512)` embeddings via identical `EEGProjectionHead` modules, and share the exact same contrastive loss, optimizer, scheduler, augmentation pipeline, and `val_mrr` early-stopping logic.
2. **Visual Feature Cache Integrity:** `ViT-B-32` (`clip_force_quick_gelu=true`, `512`-D) and `dinov2_vits14` (`384`-D) embeddings share identical image IDs and ordering across all `16,740` images (`16,540` train+val + `200` test); per-backbone normalization before concatenation (`896`-D) and slice indexing for `CLIP-only` (`[:512]`) and `DINO-only` (`[512:]`) are verified.
3. **Consistent MVNN Mode Enforcement:** `D1`, `D2`, and `D3` apply their respective whitening operators consistently across training, validation, and test evaluation.

---

## 5. Evaluation Protocol, Metrics & Provenance Requirements

### 5.1 Primary & Secondary Evaluation Regimes
All 24 checkpoints (`best.pt` selected by `val_mrr`) are evaluated on the `200`-image held-out test set (`16,224` epochs, `80..84` repeats/image) via **one frozen canonical evaluation script** on identical `float32` test arrays:
1. **Primary Protocol — All-Repeats Signal-Averaged (`i2e`):** Average whitened EEG epochs across all `80..84` repeats per test image *before* encoding (`200` queries vs. `200`-image gallery; chance R@1 = `0.50%`).
2. **Secondary Protocol 1 — Single-Trial Retrieval ($k = 1$, 10 draws):** $10$ deterministic random draws (`draw_seed ∈ {0..9}`) of $1$ trial per test image (`200` queries/draw). Reported separately from all-repeat signal averaging, with **seed SD** ($n=3$ training seeds) and **draw SD** ($10$ random draws) reported separately rather than merged.
3. **Secondary Protocol 2 — Repeat-Scaling Curves ($k \in \{1, 2, 5, 10, 20, 40\}$):** Signal-averaged subsets over $10$ deterministic random draws per $k$ (where $k=1$ anchors the single-trial point of the curve).
4. **Secondary Protocol 3 — All-Repeats Embedding-Averaged (`e2i`):** Encode each individual test trial (`16,224` embeddings), L2-normalize, and average embeddings per test image (`200` queries).

### 5.2 Primary Comparison Table Template (Signal-Averaged, Mean $\pm$ Seed SD, $n = 3$)

| Config ID | Block / Role | Factor Varied | R@1 (% $\pm$ SD) | R@5 (% $\pm$ SD) | R@10 (% $\pm$ SD) | MRR ($\pm$ SD) | Median Rank |
|---|---|---|---|---|---|---|---|
| **`C0`** (`A2/B3/C1/D1`) | Shared Anchor | `Conformer + b32q + Linear + LW-MVNN` | TBD | TBD | TBD | TBD | TBD |
| **`A1`** | Block A (Primary) | Encoder: `EEGNet` | TBD | TBD | TBD | TBD | TBD |
| **`A3`** | Block A (Primary) | Encoder: `GNNConformer` ($k=6$ `GATv2`) | TBD | TBD | TBD | TBD | TBD |
| **`B1`** | Block B (Primary) | Visual Target: `CLIP-only` (`ViT-B-32` QG) | TBD | TBD | TBD | TBD | TBD |
| **`B2`** | Block B (Primary) | Visual Target: `DINOv2-only` (`dinov2_vits14`) | TBD | TBD | TBD | TBD | TBD |
| **`C2`** | Block C (Supporting) | Image Head: `2-layer MLP` (`896→1024→512`) | TBD | TBD | TBD | TBD | TBD |
| **`D2`** | Block D (Supporting) | MVNN: Fixed `shrinkage = 0.05` | TBD | TBD | TBD | TBD | TBD |
| **`D3`** | Block D (Supporting) | MVNN: Disabled / Identity ($W_s = I_{63}$) | TBD | TBD | TBD | TBD | TBD |

*(Secondary tables will report `C0`, `A1`, `A3`, `B1`, `B2` under Single-Trial $k=1$ [Mean $\pm$ Seed SD and Draw SD], Embedding-Averaged `e2i`, and $k$-shot curves.)*

### 5.3 Mandatory Provenance Bundle per Run
Every run directory (`results/phase3/<config_id>_s<seed>/`) must archive:
* `best.pt`, `history.csv`, `test_metrics.json`, and `config_resolved.yaml`
* `provenance.json` recording:
  * **Git commit hash** (`03e24ef` or exact Phase 3 commit)
  * **Python, PyTorch, and CUDA/GPU versions**
  * **Dataset manifest SHA-256 hash** (`train_metadata.csv` & `test_trial_image_mapping.csv`)
  * **Visual feature cache SHA-256 hash** (`emb/b32q` cache files)
  * **Evaluation script SHA-256 hash**
  * **Random seed & PyTorch determinism flags** (`seed`, `cudnn.deterministic`, `cudnn.benchmark`)

---

## 6. Execution Sequence & Compute Budget

1. **Step 1 — Lock Release Baseline:** Push `03e24ef` to `origin/master` and update GitHub Release `v1.0-assets` with verified SHA-256 digests.
2. **Step 2 — Repository Readiness Audit (`PHASE3_IMPLEMENTATION_READINESS_AUDIT.md`):** Inspect `configs/`, `src/models/`, `src/training/`, `src/data/`, and `scripts/` at `03e24ef` to verify all 8 configurations and provenance hooks before training.
3. **Step 3 — Pilot Run (`C0`, `seed=42`):** Execute the single anchor pilot run, verify `val_mrr` convergence, provenance logging, and canonical evaluation output.
4. **Step 4 — Full 24-Run Matrix:** Execute all `8` unique configurations $\times$ `3` seeds (`24` runs total; estimated `18–36 GPU-hours` at `45–90 min`/run on a single T4/P100 GPU, excluding setup/debugging), aggregate with a deterministic summary script, and only then finalize manuscript claims.