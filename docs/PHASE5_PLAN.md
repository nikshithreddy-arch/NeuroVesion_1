# Phase 5A plan: visual-target depth on the frozen C0 EEG pipeline (THINGS-EEG2 sub-01 … sub-10)

**Status: FROZEN** under the git tag `phase5-frozen`. The visual caches are built (section 12, step 3) and their
SHA-256s are in section 4.6. No Phase 5 EEG run was made before the freeze.

**Pre-registration.** This document, the code that implements it and the pins in `kaggle/requirements_phase5.txt`
are frozen together under the git tag **`phase5-frozen`** before any Phase 5 EEG run. As in Phase 4, the document
never names its own commit. `phase5-go` is created on the **same** commit only after the pilot passes, and subject
runs refuse to start unless `phase5-go` exists and equals `phase5-frozen`.

## 1. Purpose and hard constraint

Phase 4 (tag `phase4-results`) established, across 10 subjects, what drives retrieval *inside* the NeuroVision
pipeline. It did not test the visual target beyond the fused final-layer CLIP ViT-B/32 + DINOv2 ViT-S/14 cache.
Two recent papers report that a **pooled intermediate layer** of a large ViT is a better EEG alignment target than its
final embedding (Shallow Alignment, arXiv:2601.21948v2; RPA, arXiv:2609.31698v2). Both chose their layer by
evaluating on the test split. Phase 5A tests the depth effect with the layer fixed **in advance from those papers**,
on an EEG pipeline that does not change at all.

Phase 5A changes **only the visual-feature cache**. The model, preprocessing, split, MVNN, loss, training, checkpoint
selection and evaluation code stay byte-identical to `phase4-results`, and Phase 5 only adds files:

```bash
git diff --exit-code phase4-results phase5-frozen -- src/ configs/ scripts/build_epochs.py scripts/run_ablation.py \
    scripts/evaluate.py scripts/run_phase4.py scripts/aggregate_phase4.py scripts/phase4_prepare_subject.py \
    kaggle/neurovision_phase4.ipynb kaggle/requirements_phase4.txt results/          # must print nothing
git diff --name-status phase4-results phase5-frozen -- src configs kaggle tests          # only A (added) lines
```

The first check is the one that proves the experiment is unchanged. Edits to files outside the training and
evaluation path (`docs/project_notes.md`, `docs/PHASE4_ROSTER.md`, `scripts/generate_paper_tables.py`,
`scripts/audit_paper_numbers.py`) are allowed and show as `M`. New Phase 5 scripts show as `A`.

## 2. Question and hypotheses

- **Primary question (depth):** with the backbone held fixed, does a pooled intermediate layer give a better target
  than the final embedding? Contrast **V2 − V1**.
- **Secondary (backbone):** does swapping the final-layer CLIP target from ViT-B/32 (OpenAI) to ViT-H/14 (LAION-2B)
  change retrieval? Contrast **V1 − B1**. Scale, pretraining data and activation all change together here, so this
  contrast is descriptive of the swap, not of scale alone.
- **Secondary (practical):** does V2 beat the Phase 4 anchor? Contrast **V2 − C0**. Backbone, depth and fusion all
  change together.
- Hypotheses are two-sided. The literature gives mixed signs for final-layer scaling: EVD-Bench Table S9 has
  H/14 > L/14 > RN50 for final-layer targets, while Shallow Alignment and ShrinkAdapter report final-layer targets
  of large models underperforming smaller ones. (EVD-Bench maps every target through a PCA-512 fitted on the
  training images, which differs from the native-dimension design used here.)

## 3. Design

| Item | Value |
|---|---|
| Subjects | sub-01 … sub-10, all 10, pre-specified. None is chosen or dropped after seeing results. |
| New configurations | **V1** `V1_h14_final` and **V2** `V2_h14_b11mean`: both are exactly the Phase 3/4 `B1_clip_only` config (`vision.features: clip`, `vision.image_head: linear`, Conformer, Ledoit–Wolf MVNN, every other key) with `dataset.embeddings_dir` pointed at the V1 or V2 cache. |
| Runs | 10 subjects × {V1, V2} × seed 42 = **20 runs**. Sub-01 is run fresh, because Phase 3 has no V1/V2 runs. |
| Comparators (read-only) | B1 and C0 seed-42 values for all 10 subjects from `results/phase4/summary/phase4_master_runs.csv` at tag `phase4-results` (sub-01 rows there come from Phase 3). They are never re-run for analysis. |
| Seeds | training 42, split 42, MVNN 0, evaluation 42 (as Phase 4) |
| Checkpoint selection | best validation EEG-to-image MRR (max 60 epochs, patience 15). Test metrics are never used for selection. |
| Validation split | the Phase 4 concept split: 83 validation concepts, hash `f30773abf132114a2bb9774b5532772e60117318404ca7acd7e4f35297040424`, checked per subject |
| Image side | LayerNorm → Linear from the cached target to the shared 512-D embedding. With native target sizes only the head's **input** width changes (896 for C0, 512 for B1, 1024 for V1, 1280 for V2), and the EEG side, including its 512-D output, is untouched. |

**Allowed config differences from the B1 rebuild:** the Phase 4 `PATH_KEYS` (which already include
`dataset.embeddings_dir`), `eeg_model.ch_names` (runtime, as in Phase 3/4), and **`vision.clip_dim`**. The last is
set at runtime by `match_vision_to_cache` from the cache array: 1024 for V1, 1280 for V2. `vision.dinov2_dim` must
stay 384. `training.run_name` is the run's own label, used only for folder and file names. It may differ only by being
exactly **`V1_h14_final_s42`** (V1) or **`V2_h14_b11mean_s42`** (V2). The run wrapper and the aggregator reject any other
name, and any other run folder under `results/phase5/sub-XX/`. (The `--pilot` run keeps the Phase 3/4 name
`B1_clip_only_s42`, is accepted only under `results/phase5/pilot/`, and is never analysed.) The run wrapper asserts
that no other key differs.

## 4. Visual targets (`scripts/phase5_build_cache.py`, built once)

### 4.1 Backbone
- OpenCLIP **`ViT-H-14`**, pretrained tag **`laion2b_s32b_b79k`** (Hugging Face hub
  `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`), GELU (no QuickGELU), fp32, `eval()`, no gradient.
- Architecture check (asserted): 32 transformer blocks, width 1280, patch 14, image 224 → 16 × 16 = 256 patch
  tokens + 1 class token, projected embedding 1024-D.
- Neither source paper names its weights tag. `laion2b_s32b_b79k` is **our choice** (the standard OpenCLIP ViT-H/14
  LAION-2B weights), and the paper says so.
- Image preprocessing: **`preprocess_val`**, the third value returned by
  `open_clip.create_model_and_transforms("ViT-H-14", pretrained="laion2b_s32b_b79k")` (deterministic resize and
  center crop, no augmentation), applied to `img.convert("RGB")`. This is the same path as
  `src/vision/clip_features.py`.
- Inference under `torch.no_grad()` in fp32, with no autocast or AMP.
- Weights file (also recorded in `cache_info.json`): `open_clip_model.safetensors`, 3,944,517,836 bytes, Hugging Face
  revision `1c2b8495b28150b8a4922ee1c8edee224c284c0c`, SHA-256
  `0084e75319a50ad85ef45377bad5bc38f2f58824459eb690048d51c9f8863be5`.
- **Image source:** the private Kaggle dataset **`sarampallivamshith/neurovision-stimuli`** used for the Phase 2 cache,
  attached read-only. `kaggle/README_KAGGLE.md` gives the dataset name and contents (`stimuli/stimuli.tsv`,
  `stimuli/training_images_full/`, `stimuli/test_images/`); the owner comes from the mount path recorded in
  `docs/audit/PHASE1_COMPLETION_AUDIT.md`.
  - Before any extraction, every stimulus id in the b32q `image_metadata.csv` (16,540 training + 200 test = 16,740)
    must resolve to an image file, or the build stops.
  - The SHA-256 of every image file is written to `image_sha256.csv` next to the cache, so the inputs are pinned as
    well as the outputs.
- **b32q provenance check (64 images, before ViT-H/14 is loaded).** It shows that the attached images, their order and
  the preprocessing are the ones behind the B1 and C0 targets:
  - b32q's `clip` array is OpenCLIP `ViT-B-32`, tag `openai`, with **QuickGELU forced** (`force_quick_gelu=True`, in its
    `cache_info.json`), `preprocess_val` on `img.convert("RGB")`, fp32, `encode_image` without normalization. The check
    uses the same settings. QuickGELU must be passed explicitly: open_clip's plain `ViT-B-32`, also in 4.3.0, uses GELU.
  - Only this identity check forces QuickGELU, matching how b32q was originally built; **ViT-H-14 stays plain GELU**
    (`force_quick_gelu=False`). The build asserts that the H/14 model has no `QuickGELU` module and that `model.visual`
    has `nn.GELU` modules, and records both settings in `cache_info.json` (`quick_gelu`).
  - The images are 64 fixed training images, evenly spaced over the sorted training stimulus ids. Features are matched
    by `stimulus_id`, after checking that the row order equals `image_metadata.csv` (`vector_id` = row number).
  - **Every** image must reach cosine ≥ 0.9999 with its b32q row, or the build stops. The minimum, median and maximum
    are logged and stored in `cache_info.json`.
  - The ViT-B/32 model is then deleted and `torch.cuda.empty_cache()` is called.
- **Build record (section 12, step 3; Kaggle Batch run).** All checks passed:
  - code commit `8ab73dfaa7ed28424f137424afa161f74603aeb7`, `git_dirty` false; open_clip_torch 4.3.0; `timm` 1.0.30,
    unchanged by the install;
  - ViT-H-14 activations: `quick_gelu_modules: 0`, `visual_gelu_modules: 32`;
  - indexing guard (section 4.3): both maximum absolute differences 0.0;
  - b32q provenance check: minimum cosine 1.00000000 and maximum |difference| 0.00e+00 on the 64 sampled training
    images. The check covers only those 64 images; from here on `image_sha256.csv` pins all 16,740 stimulus files.

Both targets come from **one call per batch**:

```python
out = model.forward_intermediates(image=batch, image_indices=[10], intermediates_only=False,
                                  image_output_fmt="NLC", image_output_extra_tokens=True,
                                  normalize=False, normalize_intermediates=False)
v1     = out["image_features"]                  # [B, 1024]
tokens = out["image_intermediates"][0]          # [B, 256, 1280]
prefix = out["image_intermediates_prefix"][0]   # [B, 1, 1280]  (class token; used by the guard only)
v2     = tokens.mean(dim=1)                     # [B, 1280]
```

This is the top-level `CLIP.forward_intermediates` of open_clip 4.3.0. `intermediates_only` must be `False`: with
`True`, open_clip returns before it computes `image_features`. `normalize` must be passed as `False`: its default is
`True`, which would L2-normalize `image_features`. The build checks the method's signature (`inspect.signature`)
before it downloads any weights, and the three shapes above on every batch.

### 4.2 V1: final embedding (1024-D)
`out["image_features"]`, unnormalized: the pooled class token after `ln_post` and `proj`. This equals
`model.encode_image(batch)` (asserted, section 4.3 guard), i.e. the output of the repo's existing `CLIPExtractor`
for this model. It is the same construction as B1's target on a different backbone.

**Normalization choice:** `src/vision/clip_features.py` does **not** L2-normalize. `CLIPExtractor` returns
`model.encode_image(batch)` as is (open_clip's default there is `normalize=False`), and `cache_embeddings.py` stores
that array unchanged, so the b32q `clip` features are raw projected embeddings. V1 matches this: no L2 normalization
(`normalize=False`). V2 is not normalized either (section 4.3).

### 4.3 V2: block 11, mean of patch tokens (1280-D)
`out["image_intermediates"][0]`: the residual-stream output of the **11th of 32 blocks** (0-based index 10), before
`ln_post`, with the class token already split off. Mean over the 256 patch tokens, unnormalized.

**Why block 11, fixed before any Phase 5 run:**
- Shallow Alignment reports the ViT-H/14 peak at about 32.3% relative depth, with relative depth defined as
  (ℓ − 1)/(L − 1). With L = 32 that gives ℓ = 1 + 0.323 × 31 = 11.0.
- RPA independently selected "OpenCLIP ViT-H/14 layer 11".
- RPA's controlled comparison at a fixed ViT-H/14 intermediate output (layer 11 per its Appendix C) has a
  parameter-free patch mean above the class token (77.03% vs 69.50% Top-1, under RPA's protocol).

Both papers chose the layer on their test split. Phase 5A takes it from them and does not sweep, so no Phase 5
result can influence the layer.

**Indexing guard (unit-tested and repeated on every cache build):**
- with the section 4.1 call, `out["image_intermediates"][0]` has shape `[B, 256, 1280]`,
  `out["image_intermediates_prefix"][0]` has shape `[B, 1, 1280]` and `out["image_features"]` has shape `[B, 1024]`;
- `out["image_features"]` equals `model.encode_image(batch)`, with `normalize=False` on both sides (max absolute
  difference ≤ 1e-5);
- `model.visual.attn_pool is None` and `model.visual.proj is not None`; then the same call with `image_indices=[31]`,
  taking `prefix[:, 0, :]` through `model.visual.ln_post` and `model.visual.proj`, reproduces `encode_image` (max
  absolute difference ≤ 1e-4 on a 32-image batch). This shows the block indexing and token layout match the model's
  own forward pass.

The measured differences are recorded in `cache_info.json`.

### 4.4 Cache format (drop-in for the existing loader)
For each of V1 and V2, a folder with the three files of the existing cache format, plus `image_sha256.csv` (section
4.1; the same file in both folders):
- `image_features.npz` with `clip` = the target array (float32, N × 1024 or N × 1280). `dinov2` = the b32q DINOv2
  array copied unchanged; it is unused under `vision.features: clip` and is present only because the loader expects
  it.
- `image_metadata.csv`: the b32q file copied **byte for byte with `shutil.copyfile`** (never read and rewritten with
  pandas), then checked against its SHA-256 (`df272bfc1ded…`). Same stimuli, same order.
- `cache_info.json`: model, tag, block index, pooling, normalization, open_clip version, weights SHA-256, dims,
  n_images, the commit SHA of the code that built it (`code_commit`) and `git_dirty` (the build stops unless the tree is
  clean), the `timm` version, the b32q provenance result (section 4.1), the indexing-guard values and the diagnostics
  below.

**Feature diagnostics (logged only).** These are computed on a fixed subset of 1,000 *training* images (the first
1,000 training stimulus ids in sorted order) for both V1 and V2:
- all values finite;
- mean, min and max L2 norm;
- max |value|;
- mean pairwise cosine similarity.

Nothing is fitted or tuned on them. A non-finite value stops the build. **No other diagnostic value changes the
layer, the pooling or anything else in this plan.**

V1 and V2 come from **one** forward pass per batch, so they describe identical image tensors. The cache is built
once on a T4, frozen by SHA-256 (section 4.6) and shared as private Kaggle datasets. No subject run rebuilds it.

### 4.5 What the cache build may and may not use
Only stimulus images and the model weights. No EEG, no labels beyond the existing stimulus metadata and no
retrieval results. The b32q cache already contains test images in the same way. The features are frozen and
nothing is fitted on them.

### 4.6 Frozen hashes

Full 64-character SHA-256s. `run_phase5.py` and `aggregate_phase5.py` compare against these exact values
(`PHASE5_CACHE_SHA256` in `scripts/run_phase5.py`; `tests/test_phase5.py` checks that it equals this table). Both scripts
refuse every run except the local synthetic smoke test if any value is not a full SHA-256.

| Cache | File | SHA-256 |
|---|---|---|
| `h14final` (V1) | `image_features.npz` | `d9a0e18c59d0a807548d89dfaf0174cfa826a1f73db457ae2d3c65a3aee56171` |
| `h14final` (V1) | `image_metadata.csv` | `df272bfc1ded7671c983a66a7809be1c45dff3bbb37652623e4903d3c1be8345` (= b32q) |
| `h14final` (V1) | `cache_info.json` | `9b9c9b07e8cad2d88b6e586942e4d6dc1f54da117125ca0f3998ad5f6c33567c` |
| `h14b11mean` (V2) | `image_features.npz` | `ca6c73f44c6b030f3ec8f8e60041d420225ce46e806eded99997d94aec3ffde1` |
| `h14b11mean` (V2) | `image_metadata.csv` | `df272bfc1ded7671c983a66a7809be1c45dff3bbb37652623e4903d3c1be8345` (= b32q) |
| `h14b11mean` (V2) | `cache_info.json` | `ddea388a308a1603cf4211c1d573ffa35f65037fee3346b3c8b9b2e51b49495f` |
| both | `image_sha256.csv` | `1e94fce6dcbe877d9b777d469338f1e1431bb65135ac97d34bf0b7e3e93ef76e` |

Private Kaggle datasets, version 1, with the four files at the root:
- V1: **`sainikshithreddy/neurovision-h14final-cache`**
- V2: **`sainikshithreddy/neurovision-h14b11mean-cache`**

Subject runs attach these two. The pilot attaches them and `neurovision-b32q-cache`, because its cache gate (section 8)
checks all three caches. The notebook identifies every cache by SHA-256, not by dataset name.

Reference, the b32q cache (B1 and C0; all three full hashes verified against
`results/phase3_final/reproducibility_manifest.json`):
`image_features.npz` `896fa13e8ce728d619bd4d9dbb90b4218120172532338d746aca037f439915c0`,
`cache_info.json` `b4200df41871b206e5498dcf94747dc3376970aecbbe6af94d63c1c7624cdfb9`.

## 5. What does not change

Everything on the EEG side and in training is as in Phase 4 B1:
- NEMAR download and preprocessing (`scripts/phase4_prepare_subject.py`, unchanged; window [-0.1, 0.8) s, 250 Hz,
  63 channels, `trial_zscore`, Ledoit–Wolf MVNN);
- the Conformer encoder, the linear image head, the loss, augmentation, epochs, patience and checkpoint rule;
- the evaluation code (the SHA-256s of `retrieval.py` and `signal_averaged.py` must equal Phase 3).

Training stays single-trial. 4-repeat-averaged training (the "5A+" idea) is **not** part of Phase 5A; if pursued it
gets its own plan.

## 6. Environment (`kaggle/requirements_phase5.txt`)

- **Subject runs:** identical to Phase 4: the same `#assert` pins (Python 3.13, torch 2.11.0+cu130, CUDA 13.0,
  Tesla T4 pinned to `cuda:0`, numpy 2.1.3, scipy 1.16.3, pandas 2.3.3, PyYAML 6.0.3, mne 1.13.2,
  torch_geometric 2.8.1).
- **Cache build only:** additionally `open_clip_torch==4.3.0`. Before the `pip install`, the cache notebook writes a
  constraints file at runtime that pins `torch==2.11.0+cu130`, the image's preinstalled `torchvision` version and every
  other asserted package (numpy, scipy, pandas, PyYAML, mne, torch_geometric), so pip cannot move any of them; the
  versions are compared again after the install.
- **`timm`: cache notebook only.** open_clip 4.3.0 needs timm ≥ 1.0.30, so this install may upgrade the preinstalled
  `timm`, in the cache notebook's session only. The versions before and after go to stdout and to `cache_info.json`. The
  pilot and the subject runs never install or use `timm`; their environment is asserted exactly as in Phase 4.
- **Step 3 of section 12 (the cache build), not the B1 pilot, verifies that `open_clip_torch==4.3.0` works with torch
  2.11.0+cu130.** The pilot and the subject runs never install or import open_clip.

## 7. One run (`scripts/run_phase5.py`)

A thin wrapper that reuses `run_phase4` (config construction, environment and git checks, provenance, attempts log,
resume) with three differences: the variant table is {V1, V2}, the visual-cache check is against section 4.6 instead
of Phase 3, and `vision.clip_dim` joins the runtime allow-list. Outputs follow the Phase 4 layout:
`results/phase5/sub-XX/<variant>_s42/`. The pilot writes to `results/phase5/pilot/` (section 8).

## 8. Pilot gate (P5, before `phase5-go`)

All pilot output goes to **`results/phase5/pilot/`** (the B1 run in `pilot/sub-01/B1_clip_only_s42/`, the gate in
`pilot/pilot_report.md` and `.json`), never to `results/phase5/sub-01/`, which holds only the analysed V1/V2 runs. The
aggregator requires a passed pilot report at the `phase5-frozen` commit.

1. **Cache gate:** both caches match section 4.6; the indexing guard (4.3) and the 64-image b32q provenance check (4.1,
   every cosine ≥ 0.9999) passed at the cache build (recorded in `cache_info.json`); the recorded `quick_gelu` settings
   are B/32 forced, H/14 off; shapes and N match b32q;
   `image_metadata.csv` is byte-identical to b32q.
2. **Wrapper-equivalence gate:** sub-01 **B1** (seed 42, b32q cache) run through `run_phase5.py` at `phase5-frozen`,
   with the Phase 4 section 6 criteria against Phase 3 B1 seed 42: valid run, exact trial counts, meta CSV hashes,
   83 validation concepts, signal-averaged R@1 within ±2.0 pp, best validation MRR within ±0.01. This run is
   **never analysed**.
3. **V1/V2 smoke check (local, in `tests/test_phase5.py`):** a synthetic 1-epoch run with a small 1024-D and
   1280-D cache completes and saves image heads with those input widths. Not analysed.

Pass → `git tag -a phase5-go <sha>` on the same commit and push it. Failure handling follows Phase 4 section 6:
re-pilot at the same tag for infrastructure failures; for code or data failures, fix and freeze under a new tag name.

## 9. Pre-specified analysis (`scripts/aggregate_phase5.py`)

- **Primary endpoint:** all-repeats signal-averaged R@1 (`sig_avg_r1`).
- **Contrasts:** V2 − V1 (**primary**), V1 − B1, V2 − C0. Each is a two-sided paired t-test across the 10 subjects
  (df = 9), with **Holm correction across the three contrasts**, α = 0.05. Also reported: d_z, the 95% t-CI of the
  mean Δ, and wins out of 10.
- **Secondary metrics** (same three contrasts, Holm within each metric, labelled secondary): R@5, R@10, MRR,
  embedding-averaged R@1, one-repeat R@1, all-trials R@1, repeat-curve R@1 at k = 2, 5, 10, 20, 40.
- **Pre-specified robustness (secondary), on the primary endpoint `sig_avg_r1` only:** exact sign-flip permutation test
  of the mean Δ; exact Wilcoxon signed-rank with **Pratt** zero handling (zeros ranked, given no sign);
  20,000-resample BCa bootstrap 95% CI of the mean Δ (seed 1). All three contrasts are tested, with Holm across them
  for each of the two tests. These three analyses are not run on any secondary metric.
- **Descriptive:** mean ± SD per configuration; per-subject values for every metric; the per-subject paired plot.
- **Interpretation rules:** claims stay hedged ("consistent with"). A non-significant contrast is reported as "no
  evidence of a difference", never as equivalence (no TOST is pre-specified). V1 − B1 and V2 − C0 are described as
  bundled changes. Sub-01's V1/V2 come from this phase, while its B1/C0 come from Phase 3; this is stated in the
  paper.
- **Validation before analysis** (the analysis refuses to run on any failure): all 20 runs valid at the
  `phase5-frozen` commit, clean, checked out as `phase5-go`; caches equal section 4.6; evaluation-script hashes equal
  Phase 3; environment identical across runs; configs differ from the B1 rebuild only in the allowed keys (section
  3); validation-concept hash equal for every subject.

## 10. Explicitly out of scope for Phase 5A

No other layers, no layer sweep, no other pooling (center, learned or attention), no trainable image-side adapters,
no 17-channel subset, no window or sampling-rate change, no 4-repeat-averaged training, no extra seeds, no
hyperparameter changes. Any later exploration of these is labelled exploratory, run separately, and never used to
pick a configuration reported as confirmatory.

## 11. Compute and people

Measured Phase 4 timings: preparation about 13 min per subject; a B1-type run about 50 min. Estimates:
- per subject: 13 + 2 × 50 ≈ 1.9 GPU h;
- all 10 subjects: ≈ 19 GPU h;
- pilot (sub-01 preparation + B1): ≈ 1.1 h;
- cache build: ≈ 0.5 h.
- **Total ≈ 21 GPU h.**

Planned split: P5 runs the cache build, the pilot and four subjects (≈ 7.6 h for the subjects); two other runners
take three subjects each (≈ 5.7 h each). Each block fits in one Batch version under the 11 h guard. Who runs which
subjects is recorded in **`docs/PHASE5_ROSTER.md`**, a separate file, so slots can change without touching this
frozen plan. Every run uses only the Kaggle account of the person running it.

## 12. Order of operations

1. Implement the new files: `scripts/phase5_build_cache.py`, `scripts/run_phase5.py`, `scripts/aggregate_phase5.py`,
   `kaggle/neurovision_phase5_cache.ipynb`, `kaggle/neurovision_phase5.ipynb`, `kaggle/requirements_phase5.txt`,
   `tests/test_phase5.py`. Then run the tests locally, plus the section 1 `git diff` checks.
2. Commit and push the code (not yet tagged). Note the full commit SHA: step 3 needs it.
3. P5 builds both caches on Kaggle (Batch run, logs kept) with `kaggle/neurovision_phase5_cache.ipynb`. The notebook
   checks out the **step 2 commit SHA**, which P5 enters in its first cell (`phase5-frozen` does not exist yet), and
   logs it to `cache_info.json` (`code_commit`, with `git_dirty` = false). This step also verifies the open_clip install
   (section 6). P5 shares the caches as private datasets and fills in section 4.6, here and in `scripts/run_phase5.py`.
   The `CODE_SHA` edit is made on Kaggle only and is not committed.
4. Freeze: commit, `git tag -a phase5-frozen`. Before pushing, check that the code that built the caches is the code
   being frozen, with `<build-sha>` = `code_commit` from `cache_info.json`:

   ```bash
   git diff <build-sha> phase5-frozen -- scripts/phase5_build_cache.py kaggle/neurovision_phase5_cache.ipynb kaggle/requirements_phase5.txt
   ```

   It must print nothing. Then push the branch and the tag.
5. Pilot (section 8). Pass → `phase5-go` on the same commit, pushed.
6. Subject runs (section 11), with zips sent to P5. Teammates keep their Kaggle notebook versions, because the
   checkpoints exist only there.
7. P5 extracts the zips (`results/phase5/` only; the zips themselves are the log archive), runs
   `python scripts/aggregate_phase5.py --phase5-root results/phase5 --expected-tag phase5-frozen`, commits, and tags
   `phase5-results`.

## 13. Escalation

As in Phase 4 section 10. In addition, any cache-hash mismatch on a subject run stops that subject. Runs are never
edited, deleted or rerun to change a result.

## 14. Open items

Open:
- Runner assignments (`docs/PHASE5_ROSTER.md`).

Resolved by the cache build (section 12, step 3):
- Cache and image hashes: in section 4.6.
- P5's account can attach `sarampallivamshith/neurovision-stimuli` (section 4.1).
- open_clip 4.3.0 installs and works with torch 2.11.0+cu130 on the Kaggle image.