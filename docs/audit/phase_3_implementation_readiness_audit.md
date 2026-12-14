# `PHASE3_IMPLEMENTATION_READINESS_AUDIT.md` — Repository Readiness Audit (`03e24ef`)

**Project:** NeuroVision (**Within-subject, concept-held-out, zero-shot image retrieval** on THINGS-EEG2, Subject 01)  
**Audited Commit:** `repo_master` `master` (`03e24efbe713e9b1d6b325348f49566efbc97c25`)  
**Audit Mode:** Read-only code & configuration inspection (`src/models/`, `src/vision/`, `src/data/`, `src/training/train_alignment.py`, `src/evaluation/retrieval.py`, `configs/phase1_repro.yaml`, `configs/ablations/step4_architectures.yaml`)  
**Verdict:** **Structurally Ready, Blocked on 3 Minimal Reproducibility Fixes + Remote Release Sync**

---

## 1. Executive Readiness Summary

The `03e24ef` codebase already implements all model architectures (`eegnet`, `conformer`, `gnn_conformer`), visual target modes (`both`, `clip`, `dino`), image projection heads (`linear`, `mlp`), MVNN modes (`"auto"`, fixed float shrinkage, disabled), and evaluation protocols (`trial_e2i`, `e2i`, `i2e`, `signal_averaged.all_repeats`, and `signal_averaged.curve`) required by `PHASE3_EXPERIMENT_PLAN.md` (8 unique configurations $\times$ 3 seeds = 24 runs).

However, read-only inspection of `src/training/train_alignment.py` and `src/models/eeg_encoder.py` identified **three methodological/reproducibility catches** that must be resolved before running the pilot `C0` (`seed=42`) or the 24-run matrix:

1. **Seed Coupling to Data Split (`train_alignment.py` L477–478):** `split_by_stimulus` uses `cfg["seed"]`, meaning seeds `42`, `123`, and `2026` would train and validate on **different** 830-image concept splits rather than a fixed validation split.
2. **Seed Coupling to MVNN Subsampling & Test Draws (`train_alignment.py` L200–201, L506–508):** `fit_mvnn_for_run` and `evaluate_signal_averaged` also reuse `cfg["seed"]` instead of fixed `mvnn_seed` / `eval_seed` values.
3. **Missing Run Provenance Bundle (`train_alignment.py` L290–291, L510–512):** Runs currently save `config.yaml`, `history.csv`, `best.pt`, `mvnn_whitening.npz`, and `test_metrics.json`, but do not log `provenance.json` (git commit, Python/PyTorch/CUDA/GPU versions, dataset manifest hash, feature cache hash, eval script hash, and determinism flags).

---

## 2. Configuration-to-Code Mapping Matrix (All 8 Unique Phase 3 Configs)

| Config ID | Block / Role | YAML Override(s) vs. `C0` | Code Path Verified (`03e24ef`) | Readiness Status |
|---|---|---|---|---|
| **`C0`** | Shared Anchor (`A2/B3/C1/D1`) | `encoder_type: conformer`, `vision.features: both`, `vision.image_head: linear`, `preprocessing.mvnn.enabled: true`, `shrinkage: "auto"` | `build_eeg_encoder` (`eeg_encoder.py` L54–63), `ImageProjectionHead` (`image_projection.py` L22–52), `fit_groups` (`mvnn.py` L118–140) | **Ready** (after seed-decoupling & provenance patch) |
| **`A1`** | Block A (Primary) | `eeg_model.encoder_type: eegnet` | `EEGNetEncoder` (`eeg_encoder.py` L34–43, `eegnet_encoder.py` L34–134) | **Ready with caveat:** Reads `eeg_model.dropout` (`0.25`), *not* `eeg_model.conformer.dropout` (`0.4`/`0.5`). Set `eeg_model.dropout` explicitly in YAML. |
| **`A3`** | Block A (Primary) | `eeg_model.encoder_type: gnn_conformer` | `GNNConformerEncoder` (`eeg_encoder.py` L65–82, `spatial_gnn.py` L139–226) | **Ready with caveat:** Uses mean pooling (`tokens.mean(dim=1)`) vs. `AttentionPool1d` in `EEGConformerEncoder`. Requires `torch_geometric` and `mne` on GPU host. |
| **`B1`** | Block B (Primary) | `vision.features: clip` | `ImageProjectionHead` (`image_projection.py` L33, L48–49) | **Ready** (`in_dim = clip_dim = 512`). |
| **`B2`** | Block B (Primary) | `vision.features: dino` | `ImageProjectionHead` (`image_projection.py` L33, L50–51) | **Ready** (`in_dim = dinov2_dim = 384`). |
| **`C2`** | Block C (Supporting) | `vision.image_head: mlp` | `ImageProjectionHead` (`aligner.py` L67, `image_projection.py` L34–41) | **Ready** (`LayerNorm(896) -> Linear(896,1024) -> GELU -> Dropout(0.2) -> Linear(1024,512) -> L2Norm`). |
| **`D2`** | Block D (Supporting) | `preprocessing.mvnn.shrinkage: 0.05` | `_shrunk_cov` (`mvnn.py` L40–50), `mvnn_settings` (`train_alignment.py` L183–189) | **Ready** (accepts float in `[0.0, 1.0]`). |
| **`D3`** | Block D (Supporting) | `preprocessing.mvnn.enabled: false` | `run_training` (`train_alignment.py` L481–494) | **Ready** (`mvnn = None` passed consistently to both `ThingsEEGDataset` train and test splits). |

---

## 3. Detailed Code Verification Findings

### 3.1 Architecture Input/Output & Regularization Compatibility
* **Shared Input/Output Contract (Verified):** `EEGNetEncoder`, `EEGConformerEncoder`, and `GNNConformerEncoder` all accept `(batch, 63, 225)` tensors, project to `rep_dim = 512`, and pass into the identical `EEGProjectionHead` (`LayerNorm(512) -> Linear(512,512) -> GELU -> Dropout(0.1) -> Linear(512,512) -> L2Norm`).
* **Shared Training Loop (Verified):** All encoders share identical `info_nce_loss` (symmetric, fixed $\tau = 0.07$, `label_smoothing = 0.1`), `AdamW` optimizer, linear warmup + cosine decay scheduler, `augment_batch` policy, and `val_e2i_mrr` early-stopping logic (`train_alignment.py` L275–434).
* **Dropout Discrepancy Caught (`step4_architectures.yaml` vs. `eeg_encoder.py`):**
  * `step4_architectures.yaml` sets `eeg_model.conformer.dropout: 0.5` under `common`, which affects `EEGConformerEncoder` and `GNNConformerEncoder` (`eeg_encoder.py` L51), but **does not** affect `EEGNetEncoder` (`eeg_encoder.py` L41 reads `eeg_model.dropout`, defaulting to `0.25`).
  * `step4_architectures.yaml` also defines 4 variants (`conformer`, `eegnet`, `eegnet_lr1e-3`, `gnn_conformer`) $\times$ 3 seeds (`42, 43, 44`) = 12 runs, which does **not** match the Phase 3 Block A specification (`A1`, `C0`, `A3` $\times$ seeds `42, 123, 2026`). Phase 3 must use dedicated frozen YAML configs rather than reusing `step4_architectures.yaml` directly.
* **Pooling Difference Documented:** `EEGConformerEncoder` uses `AttentionPool1d` (`eeg_conformer.py` L81), whereas `GNNConformerEncoder` uses mean pooling (`spatial_gnn.py` L226). This confirms that Block A must be reported as an **architecture-family comparison** unless pooling is explicitly matched.

### 3.2 Visual Feature Cache Verification (Pending Pre-Run Check on GPU Host)
* `match_vision_to_cache` (`train_alignment.py` L117–125) dynamically sets `vision.dinov2_dim` and `vision.clip_dim` from the loaded `.npz` cache.
* **Pre-Block-B Check Required:** Before running `B1`, `B2`, and `C0` on the GPU/Kaggle environment, inspect `emb/b32q/image_features.npz` and `image_metadata.csv` to verify:
  1. `clip_force_quick_gelu=true` was used to generate the `512`-D `ViT-B-32` vectors.
  2. `dinov2_vits14` (`384`-D) and `ViT-B-32` (`512`-D) align 1-to-1 across all `16,740` image IDs.
  3. Whether `dinov2_feats` and `clip_feats` are individually L2-normalized prior to `torch.cat([dinov2_feats, clip_feats], dim=-1)` (`image_projection.py` L47).

### 3.3 Environment & Compute Boundary
* **Local WSL Environment (Verified):** Python `3.12.3`, PyTorch `2.15.0+cpu`, `CUDA Available: False`. Suitable for code/config auditing and lightweight unit tests only.
* **Training Environment (Kaggle / GPU):** All 24 Phase 3 runs (plus the `C0` pilot) must execute on the GPU environment, with its exact Python, PyTorch, CUDA, and GPU model recorded in `provenance.json`.

---

## 4. Minimal Pre-Phase-3 Patch Specification

Before launching the `C0` (`seed=42`) pilot, apply **only** these three targeted, non-architectural changes to `src/training/train_alignment.py`:

1. **Decouple `split_seed` from training `seed`:** Add `training.split_seed` (default `42`) and pass `split_seed` to `split_by_stimulus(...)` (L477–478) so all 24 runs share the exact same `15,710` train / `830` concept-held-out validation split.
2. **Decouple `mvnn_seed` and `eval_seed` from training `seed`:** Pass a fixed `mvnn_seed` (default `0` or `42`) to `fit_mvnn_for_run` (L200–201) and a fixed `eval_seed` (default `42`) to `evaluate_signal_averaged` (L506–508) so MVNN subsampling and the 10-draw $k$-curve sampling are identical across seeds `42`, `123`, and `2026`.
3. **Write `provenance.json` per run:** Save git commit hash, Python/PyTorch/CUDA/GPU info, dataset manifest SHA-256, visual feature cache SHA-256, evaluation script SHA-256, and seed/determinism flags alongside `test_metrics.json`.

---

## 5. Gate Checklist Before Starting Phase 3 Training

- [ ] **Remote & Release Sync:** Back up existing `v1.0-assets`, push `03e24ef` to `origin/master`, upload the six synchronized Option C files to `v1.0-assets`, and verify SHA-256 digests.
- [ ] **Apply Minimal Patch:** Decouple `split_seed`, `mvnn_seed`, and `eval_seed`, and add `provenance.json` logging in `src/training/train_alignment.py`.
- [ ] **Verify `b32q` Feature Cache:** Confirm ID alignment, `QuickGELU` flag, and per-backbone feature norms on the GPU/Kaggle host.
- [ ] **Freeze Phase 3 YAML Configs:** Create frozen YAML definitions for the 8 unique configurations (`C0`, `A1`, `A3`, `B1`, `B2`, `C2`, `D2`, `D3`) with explicit `eeg_model.dropout` and seeds `[42, 123, 2026]`.
- [ ] **Execute Pilot Run (`C0`, `seed=42`):** Confirm `val_mrr` convergence, `provenance.json` output, and canonical test evaluation before launching the remaining 23 runs.