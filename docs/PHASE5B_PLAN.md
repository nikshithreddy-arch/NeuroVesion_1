# Phase 5B plan: depth × pooling controls on the frozen ViT-H/14 target (THINGS-EEG2 sub-01 … sub-10)

**Status: FINAL DRAFT (2026-12-22), decisions D1–D7 recorded below. Not frozen.** Nothing in this file binds until it
is committed with the code that implements it and tagged **`phase5b-frozen`**. Items still open are listed in section 14.

**Pre-registration.** This document, the code that implements it and the pins it uses are frozen together under the
git tag **`phase5b-frozen`** before any Phase 5B EEG run. As in Phases 4 and 5A, the document never names its own
commit. `phase5b-go` is created on the **same** commit only after the pilot passes (section 8), and subject runs refuse
to start unless `phase5b-go` exists and equals `phase5b-frozen`.

## 0. Decisions (2026-12-22)

**D1 — Labels.** Every label and name uses the **1-based block number**: caches `h14b11cls`, `h14b32mean`, `h14b32cls`;
config IDs **V3 = B11-CLS**, **V4 = B32-patch**, **V5 = B32-CLS**. The code keeps the 0-based indices `LAYER = 10` and
`LAYER_LAST = 31` (`scripts/phase5b_build_cache.py`). The mapping, stated once:

| Label | Block (1-based, of 32) | Code index (0-based) | Token(s) | Config | Cache |
|---|---|---|---|---|---|
| B11-patch | 11 | `LAYER = 10` | mean of tokens 1…256, pre-`ln_post` | V2 (5A, frozen) | `h14b11mean` (5A) |
| B11-CLS | 11 | `LAYER = 10` | token 0 (class), pre-`ln_post` | **V3** `V3_h14_b11cls` | `h14b11cls` |
| B32-patch | 32 (final) | `LAYER_LAST = 31` | mean of tokens 1…256, pre-`ln_post` | **V4** `V4_h14_b32mean` | `h14b32mean` |
| B32-CLS | 32 (final) | `LAYER_LAST = 31` | token 0 (class), pre-`ln_post` | **V5** `V5_h14_b32cls` | `h14b32cls` |
| final embedding | 32 + `ln_post` + `proj` | 31 | class token → `ln_post` → `proj` (1024-D) | V1 (5A, frozen) | `h14final` (5A) |

**D2 — Gates G1/G2.** PASS iff **every row's cosine ≥ 0.9999** AND **max |difference| ≤ max(1e-4, 1e-5 × max |reference|)**.
Expected: 0.0 / 1.0. `cache_info.json` of each new cache records its **activation statistics** over all 16,740 rows
(min, max, mean |x|, mean row L2 norm) and the **gate results** (G1–G3; G4 is the hash manifest written after the
folders). After the build, a copy of the three `cache_info.json`, `phase5b_cache_hashes.json` and `phase5b_gates.json` is
committed under `results/phase5b/cache/` with `git add -f` (`.gitignore` ignores `/results/`).

**D3 — Pilot.** Sub-01 **V2** run through the 5B wrapper must reproduce the 5A sub-01 V2 run on **all 9 metrics with
Δ = 0 exactly**. On any non-zero Δ: no `phase5b-go`; diagnose, fix, and re-freeze under a **new tag**. The checkpoint
SHA-256 versus 5A (`805cc99e…`) is **reported, not gated**.

**D4 — Reruns.** First, **same-account resume** per the 5A rule (attach the previous committed version; valid runs are
skipped). The standby accounts (`dilipili`, `sarampallivamshith`) take over a batch only after **2 failed attempts** on
the assigned account **or quota exhaustion**. Finished subjects (all their runs with a valid `run_record.json` and a
matching checkpoint hash) are **kept**; only **unfinished subjects** are rerun, at the **exact `phase5b-go` commit**.
Every rerun is logged in `docs/PHASE5B_ROSTER.md`. A **failed attempt** is a committed version that ends in an error; a
clean time-guard stop is a resume, not a failure. A standby account keeps a finished run of an unfinished subject only
if the original version's output is attached and the run's `run_record.json` and `best.pt` SHA-256 verify; otherwise
the whole subject is rerun (section 14).

**D5 — Pins.** `kaggle/requirements_phase5.txt` is reused **unchanged** (no `requirements_phase5b.txt`). Its SHA-256,
checked by `scripts/run_phase5b.py` before every real run and by the aggregator:
`86d15201c5d967cac575ec219d8cc055e202431513d21c1087142900f196a389`.

**D6 — Public caches (verified).** The three new caches are **public** Kaggle datasets, licence **"Other (specified in
description)"**. Each dataset's description is the shared block below, verbatim, with only its `Model:` line replaced
by that cache's line.

Shared block:

```text
Precomputed image embeddings for the NeuroVision EEG-to-image retrieval project (Phase 5B visual target).
No stimulus images or raw EEG are included.

Stimuli: features are derived from the THINGS image database (Hebart et al., 2019,
PLOS ONE). THINGS images are licensed for academic use only; these derived
features are shared for non-commercial academic research only.

EEG data and concept splits: THINGS-EEG2 (Gifford et al., 2022, NeuroImage),
CC BY 4.0, https://osf.io/3jk45/

Model: <per-cache line below>
Code: https://github.com/nikshithreddy-arch/NeuroVesion_1
```

Per-cache Model lines:

```text
- h14b11cls:  OpenCLIP ViT-H-14 (laion2b_s32b_b79k, plain GELU) — block 11 of 32 (0-based LAYER=10) class token, pre-ln_post (1280-D)
- h14b32mean: OpenCLIP ViT-H-14 (laion2b_s32b_b79k, plain GELU) — final block 32 of 32 (0-based LAYER=31) 256-patch mean, pre-ln_post (1280-D)
- h14b32cls:  OpenCLIP ViT-H-14 (laion2b_s32b_b79k, plain GELU) — final block 32 of 32 (0-based LAYER=31) class token, pre-ln_post (1280-D)
```

**D7 — P3 wording (pre-registered verbatim).** "P3 compares the frozen projected embedding (V1) with the un-projected
final-block class token (V5). Because the image head re-normalizes its input, P3 mainly reflects ln_post's learned
scale and shift plus the fixed 1280→1024 projection, not normalization itself."

**Also decided:** open_clip's pooling of the final embedding is re-checked on the pinned **4.3.0** during the cache build
(`pooling_record`, logged and stored as `pooling_check` in `cache_info.json`), and the tiny-ViT smoke test
(`scripts/phase5b_smoke_tiny_vit.py`) runs on 4.3.0 in the cache notebook. The local check used open_clip 4.2.2.

## 1. Purpose and hard constraint

Phase 5A (tag `phase5-results`) compared two ViT-H/14 targets: **V1**, the final embedding (block 32 class token after
`ln_post` and `proj`, 1024-D), and **V2**, the mean of the 256 patch tokens after block 11 (pre-`ln_post`, 1280-D).
V2 − V1 changes three things at once: depth (block 11 vs block 32), pooling (patch mean vs class token) and the
`ln_post` + projection step (with the 1280 → 1024 dimension change). Phase 5B adds three 1280-D pre-`ln_post` controls,
which separate these three factors:

| | class token | patch mean (256 tokens) |
|---|---|---|
| block 11 | **B11-CLS** (new, V3) | **B11-patch** = 5A **V2** (frozen) |
| block 32 (final) | **B32-CLS** (new, V5) | **B32-patch** (new, V4) |
| block 32 + `ln_post` + `proj` (1024-D) | **V1** (5A, frozen) | — |

(The labels are not the Phase 3 configs B1/B2; the config IDs are V3–V5 to keep the two apart. Block numbers: D1.)

Phase 5B changes **only the visual-feature cache**, exactly as 5A did. The model, preprocessing, split, MVNN, loss,
training, checkpoint selection and evaluation code stay byte-identical to `phase5-results`, and Phase 5B only adds
files. `scripts/phase5b_frozen_check.py` enforces this:

```bash
python scripts/phase5b_frozen_check.py --base phase5-results --head phase5b-frozen     # must print PASS (exit 0)
```

It runs `git diff --name-status -M <base> <head>` over the frozen paths: `src/`, `configs/` and `results/` (minus
Phase 5B's own `configs/phase5b/` and `results/phase5b/`, which are not frozen), the frozen scripts
(`build_epochs.py`, `run_ablation.py`, `evaluate.py`, `run_phase4.py`, `aggregate_phase4.py`,
`phase4_prepare_subject.py`, `phase5_build_cache.py`, `run_phase5.py`, `aggregate_phase5.py`), the frozen notebooks
and pins (`kaggle/neurovision_phase4.ipynb`, `kaggle/requirements_phase4.txt`, `kaggle/neurovision_phase5.ipynb`,
`kaggle/neurovision_phase5_cache.ipynb`, `kaggle/requirements_phase5.txt`) and `tests/test_phase4.py`,
`tests/test_phase5.py`. It **fails on any M, D, R or T** (or any status other than A) on a frozen path, so no Phase 3,
4 or 5A file (`results/phase3_final/`, `results/phase4/summary/`, `results/phase5/`, the frozen code) can be modified,
deleted, renamed or retyped. It **also fails on an added file (A) under a frozen path unless the path is in an
explicit allowlist**, currently only `results/phase4/robustness_posthoc/` (post-hoc Phase 4 robustness outputs
committed after `phase5-results`, not part of the 5B experiment). A new file under, say, `results/phase5/` fails.
Extending the allowlist is an explicit, reviewed edit of the script. New Phase 5B files outside the frozen paths
(`scripts/`, `kaggle/`, `tests/`, `docs/`) and edits outside the training and evaluation path
(`scripts/audit_paper_numbers.py`, `scripts/generate_paper_tables.py`, paper files) are not checked. Checked on
2026-12-22 for `phase5-results..HEAD`: PASS (the only added frozen-path files are the three allowlisted
`results/phase4/robustness_posthoc/` files; `configs/phase5b/` is excluded).

## 2. Questions and contrasts

The three contrasts below form a **new Holm family, separate from Phase 5A**. The 5A family (V2 − V1, V1 − B1,
V2 − C0) is closed and is not re-tested or re-corrected.

- **P1 — depth at fixed pooling (patch mean):** **V2 − V4** (B11-patch − B32-patch). Same pooling, same 1280-D, no
  `ln_post`; only the block changes (11 vs 32).
- **P2 — pooling at fixed depth (block 11):** **V2 − V3** (B11-patch − B11-CLS). Same block, same 1280-D, no `ln_post`;
  only the pooling changes (patch mean vs class token).
- **P3 — the `ln_post` + projection step:** **V5 − V1** (B32-CLS − final embedding). Same block and token; V1 adds
  `ln_post` and `proj`, which also changes the target from 1280-D to 1024-D. P3 is a **bundled** contrast and is
  described with the D7 wording.
- Hypotheses are two-sided. No direction is pre-specified.

**Descriptive only (no test):** **D1 = V4 − V5** (B32-patch − B32-CLS, pooling at the final block); the 2 × 2 depth ×
pooling interaction **(V2 − V3) − (V4 − V5)**, per subject and as mean ± SD; all 12 metrics (section 9).

## 3. Design

| Item | Value |
|---|---|
| Subjects | sub-01 … sub-10, all 10, pre-specified. None is chosen or dropped after seeing results. |
| New configurations | **V3** `V3_h14_b11cls` (B11-CLS), **V4** `V4_h14_b32mean` (B32-patch), **V5** `V5_h14_b32cls` (B32-CLS), one file each in `configs/phase5b/` (plus `pilot_V2_h14_b11mean.yaml`). Each is exactly the Phase 3/4 `B1_clip_only` config, as used for 5A V1/V2 (`vision.features: clip`, `vision.image_head: linear`, Conformer, Ledoit–Wolf MVNN, every other key), with `dataset.embeddings_dir` pointed at the new cache; input width 1280, everything else equal to 5A V2. The YAML files hold the variant table (names, cache, block, pooling, `clip_dim: 1280`, `expected_trainable_params: 4534545`), not training keys. |
| Runs | 10 subjects × {V3, V4, V5} × seed 42 = **30 runs**. |
| Comparators (read-only) | V1 and V2 seed-42 values for all 10 subjects from `results/phase5/summary/phase5_master_runs.csv` and `phase5_repeat_curve.csv`, required to equal tag `phase5-results` (git blob check). They are never re-run for analysis (the pilot's V2 rerun is never analysed). |
| Seeds | training 42, split 42, MVNN 0, evaluation 42 (as Phases 4 and 5A) |
| Checkpoint selection | best validation EEG-to-image MRR (max 60 epochs, patience 15). Test metrics are never used for selection. |
| Validation split | the Phase 4 concept split: 83 validation concepts, hash `f30773abf132114a2bb9774b5532772e60117318404ca7acd7e4f35297040424`, checked per subject |
| Image side | LayerNorm → Linear(1280 → 512), identical to 5A V2. **Trainable parameter count: 4,534,545** (5A V2 logged this value; 5A V1 at 1024-D logged 4,402,961). `run_phase5b.py` asserts it **at startup** from the resolved config (before any guard or I/O) and again on the `params=` line the training code logs; the run record stores it; the aggregator rejects any other value. |

**Allowed config differences from the B1 rebuild:** exactly as 5A section 3: the Phase 4 `PATH_KEYS`,
`eeg_model.ch_names` (runtime), `vision.clip_dim` (set at runtime from the cache: **1280** for V3, V4, V5 and the
pilot's V2), and `training.run_name`, which must be exactly `V3_h14_b11cls_s42`, `V4_h14_b32mean_s42` or
`V5_h14_b32cls_s42`. The wrapper and aggregator reject any other name and any other run folder under
`results/phase5b/sub-XX/`. (The `--pilot` run keeps the 5A name `V2_h14_b11mean_s42`, is accepted only under
`results/phase5b/pilot/`, and is never analysed.) Every other hyperparameter is frozen as in 5A.

## 4. Visual targets (`scripts/phase5b_build_cache.py`, built once)

The builder is derived from the frozen 5A builder `scripts/phase5_build_cache.py` with the smallest possible diff: every
5A helper (pins, signature and architecture checks, the 5A `forward_targets` and `indexing_guard`, image resolution and
hashing, b32q provenance, diagnostics, cache writing) is kept byte for byte (`tests/test_phase5b.py` checks this); the
5B parts are the two-index forward call, the extraction of five arrays, the pooling check, gates G1–G4 and the
activation statistics.

### 4.1 Backbone (same as 5A, section 4.1)
- OpenCLIP **`ViT-H-14`**, pretrained tag **`laion2b_s32b_b79k`**, plain GELU (`force_quick_gelu=False`), fp32,
  `eval()`, `torch.no_grad()`, no autocast; `preprocess_val` on `img.convert("RGB")`; batch size 32.
- **Same weights as 5A** (asserted, build stops otherwise): `open_clip_model.safetensors`, 3,944,517,836 bytes,
  Hugging Face revision `1c2b8495b28150b8a4922ee1c8edee224c284c0c`, SHA-256
  `0084e75319a50ad85ef45377bad5bc38f2f58824459eb690048d51c9f8863be5`.
- `open_clip_torch==4.3.0` and the 5A constraints/`timm` handling (5A section 6), cache notebook only.
- Same image source (`sarampallivamshith/neurovision-stimuli`, attached read-only), same stimulus-id resolution, same
  `image_sha256.csv`, same 64-image b32q provenance check (cosine ≥ 0.9999 for every image).
- Architecture check as 5A (32 blocks, width 1280, patch 14, image 224 → 256 patch tokens + 1 class token, projected
  1024-D, `attn_pool is None`, `quick_gelu_modules: 0`, `visual_gelu_modules: 32`).

**Pooling of the final embedding is the class token, not a global average pool.** The open_clip `ViT-H-14.json`
model config sets only `embed_dim`, `image_size`, `layers`, `width`, `head_width` and `patch_size` in `vision_cfg`, so
the `CLIPVisionCfg` defaults apply: `pool_type='tok'`, `attentional_pool=False`, `final_ln_after_pool=False`. The
vision tower therefore applies `ln_post` to every token, takes `x[:, 0]` (the class token) and multiplies by `proj`.
(Read from the local open_clip 4.2.2 install, and confirmed there by the tiny-ViT smoke test.) The 5A indexing guard
already showed this empirically on the real model (block 31's class token through `ln_post` and `proj` reproduced
`encode_image`, 5A section 4.3, max |difference| 0.0). The 5B build re-asserts it on **4.3.0** with the real weights:
`model.visual.pool_type == "tok"`, `model.visual.attn_pool is None`, `model.visual.final_ln_after_pool is False`, or the
build stops; the result is printed and stored as `pooling_check` in every `cache_info.json`.

Note that **B32-patch is not open_clip's `pool_type='avg'`**: `avg` would mean-pool *after* `ln_post`. B32-patch is
the pre-`ln_post` mean, matching V2's construction at block 11.

### 4.2 One forward call per batch

```python
out = model.forward_intermediates(image=batch, image_indices=[10, 31], intermediates_only=False,
                                  image_output_fmt="NLC", image_output_extra_tokens=True,
                                  normalize=False, normalize_intermediates=False)
t11, t32 = out["image_intermediates"]          # [B, 256, 1280] each: blocks 11 and 32, pre-ln_post
p11, p32 = out["image_intermediates_prefix"]   # [B, 1, 1280] each (class token)
final    = out["image_features"]               # [B, 1024]   reported vs h14final only, not stored

b11cls  = p11[:, 0, :]                         # V3  B11-CLS    1280-D
b32mean = t32.mean(dim=1)                      # V4  B32-patch  1280-D
b32cls  = p32[:, 0, :]                         # V5  B32-CLS    1280-D
b11mean = t11.mean(dim=1)                      # gate G1 only, not stored (V2 stays the frozen 5A cache)
v1_rebuilt = model.visual.ln_post(b32cls) @ model.visual.proj   # gate G2 only, not stored
```

All three new targets are pre-`ln_post` and unnormalized (no L2 normalization), as 5A V2. The call keeps every 5A
keyword; the signature check of 5A runs first. The 5A `forward_targets` helper requires exactly one index, so the 5B
builder has its own `forward_targets_5b`; gate G3 ties it to the frozen one.

### 4.3 Cache-build gates (all must pass before `phase5b-frozen`)

G1 and G2 are computed on **all 16,740 images**, in the cache build's own Batch run. Results go to every
`cache_info.json` (G1–G3) and to `phase5b_gates.json` (G1–G4). **Any failure stops the build with exit code 1**; no
cache folder is written, only `phase5b_gates_FAILED.json` for diagnosis. **A tolerance is never relaxed after the build
has run**; changing one needs a dated amendment to this plan, with the reason, before a new build.

- **G1 — builder equivalence (B11-patch):** `b11mean` vs the `clip` array of the frozen `h14b11mean`
  `image_features.npz` (SHA-256 `ca6c73f4…`, checked in full against 5A section 4.6 before anything is downloaded).
  **Rule (D2):** every row's cosine ≥ **0.9999** and max |difference| ≤ **max(1e-4, 1e-5 × max |reference|)**.
  **Expected 0.0 / 1.0**: same weights, images, preprocessing, fp32, batch size and T4 kernels. The two bounds are
  the ones 5A pre-registered for "the same quantity computed twice in fp32" (`TOL_LAST_BLOCK` = 1e-4,
  `MIN_PROVENANCE_COSINE` = 0.9999); the relative term keeps the absolute bound meaningful if activations at block 11
  or 32 are large. Any real change of image, order, preprocessing, block index or weights moves rows far below cosine
  0.9999. Recorded: max |difference|, max |reference|, the tolerance used, the minimum row cosine and the number of
  rows below 0.9999.
- **G2 — `ln_post` + `proj` equivalence (B32-CLS → V1):** `v1_rebuilt` vs the `clip` array of the frozen `h14final`
  npz (SHA-256 `d9a0e18c…`). Same rule and record. Also reported (same rule, not gating): `final`
  (`image_features`) vs `h14final`, expected 0.0.
- **G3 — indexing, pooling, inputs and metadata:**
  - the 5A indexing guard on the 32-image guard batch (shapes; `image_features` = `encode_image`, ≤ 1e-5; block 31
    class token through `ln_post` + `proj` = `encode_image`, ≤ 1e-4);
  - the two-index guard: on the guard batch, block-10 and block-31 tokens and class tokens from the two-index call
    equal those from the frozen 5A single-index call (`phase5_build_cache.forward_targets`): max |difference| = 0.0;
  - class-token pooling asserted on the installed open_clip (section 4.1);
  - `image_sha256.csv` byte-identical to 5A (SHA-256 `1e94fce6dcbe877d9b777d469338f1e1431bb65135ac97d34bf0b7e3e93ef76e`),
    checked before any model is loaded;
  - `image_metadata.csv` copied byte for byte from b32q and equal to SHA-256
    `df272bfc1ded7671c983a66a7809be1c45dff3bbb37652623e4903d3c1be8345`;
  - `dinov2` array copied unchanged from b32q; read-back through the training loader as in 5A.
- **G4 — SHA-256 manifest:** the SHA-256 of the three new `image_features.npz` files, and of every other file in the
  three folders, is written to `phase5b_cache_hashes.json` (and `phase5b_gates.json`) and copied into section 4.6 and
  into `PHASE5B_CACHE_SHA256` in `scripts/run_phase5b.py` (`tests/test_phase5b.py` checks the two agree).
  `image_metadata.csv` and `image_sha256.csv` must have the expected hashes in every folder. Every script refuses any
  run except the local synthetic smoke test while a value is not a full SHA-256.

**Activation statistics** (D2: min, max, mean |x|, mean row L2 norm over all rows) and the 5A feature diagnostics
(finite values, L2 norms, max |value|, mean pairwise cosine on the first 1,000 sorted training ids) are logged for all
three caches and stored in `cache_info.json`. **Nothing is chosen or tuned on them.**

### 4.4 Cache format and layout
As 5A section 4.4, one folder per cache, four files at the root:
`image_features.npz` (`clip` = N × 1280 float32; `dinov2` = b32q copy), `image_metadata.csv` (b32q byte copy),
`image_sha256.csv` (= 5A), `cache_info.json` (model, tag, block index and number, label, pooling and the pooling check,
normalization, versions, weights record, `code_commit`, `git_dirty` = false, gates G1–G3, activation statistics,
diagnostics).

| Cache | Config | Label | Block (1-based / 0-based) | Pooling | Kaggle dataset (public, version 1, D6) |
|---|---|---|---|---|---|
| `h14b11cls` | V3 | B11-CLS | 11 / 10 | class token, pre-`ln_post` | `sainikshithreddy/neurovision-h14b11cls-cache` |
| `h14b32mean` | V4 | B32-patch | 32 / 31 | mean of 256 patch tokens, pre-`ln_post` | `sainikshithreddy/neurovision-h14b32mean-cache` |
| `h14b32cls` | V5 | B32-CLS | 32 / 31 | class token, pre-`ln_post` | `sainikshithreddy/neurovision-h14b32cls-cache` |

The build attaches b32q, `h14final` and `h14b11mean` (for G1/G2) read-only. Subject runs attach the three new caches.
The pilot also attaches `h14b11mean` (it trains on it); it does not need b32q (section 8.1).
Caches are identified by SHA-256, not by dataset name. After the build, the three `cache_info.json`,
`phase5b_cache_hashes.json` and `phase5b_gates.json` are committed under `results/phase5b/cache/` (`git add -f`).

### 4.5 What the cache build may and may not use
As 5A section 4.5: stimulus images, the model weights and the existing caches only. No EEG, no labels beyond the
stimulus metadata, no retrieval results.

### 4.6 Frozen hashes
Filled from the build (G4) at commit `6d03a18453240ed3c986c89103de5eb8397b8d91`; records in
`results/phase5b/cache/`. 5A values (`h14final`, `h14b11mean`, `image_sha256.csv`, b32q) are unchanged and are
re-checked, not re-written.

| Cache | File | SHA-256 |
|---|---|---|
| `h14b11cls` (V3) | `image_features.npz` | `83e4c05364a6d75593eebd4490c08d5d10669a09a16bf83d9d04b96970ade619` |
| `h14b11cls` (V3) | `cache_info.json` | `e932e97213ba9b2148095002d26ae3aac468f410123af43123fc5c636afbe20b` |
| `h14b32mean` (V4) | `image_features.npz` | `b5cb3d3143ee0e1419781bdeb443afe36f19f82b5cd7dc65bdd8b0df394f7519` |
| `h14b32mean` (V4) | `cache_info.json` | `677c963434566d978ed45cbb93f621f75bd6b12262db5f10fd17d45f07c6b8fc` |
| `h14b32cls` (V5) | `image_features.npz` | `d2a7d809595906e32d3625be3e5d65ea985fde6fe942f9f72d225b7e1125e370` |
| `h14b32cls` (V5) | `cache_info.json` | `7f60e8d80db4e6570aace76dbd64dab01a1869981b2a921217af7c0fa9743295` |
| all three | `image_metadata.csv` | `df272bfc1ded7671c983a66a7809be1c45dff3bbb37652623e4903d3c1be8345` (= b32q) |
| all three | `image_sha256.csv` | `1e94fce6dcbe877d9b777d469338f1e1431bb65135ac97d34bf0b7e3e93ef76e` (= 5A) |

**Kaggle dataset status: pending** (2026-12-23). Not yet confirmed live as public, version 1 datasets (D6):
`sainikshithreddy/neurovision-h14b11cls-cache`, `sainikshithreddy/neurovision-h14b32mean-cache`,
`sainikshithreddy/neurovision-h14b32cls-cache`. The hashes above, not the slugs, identify the caches.

## 5. What does not change
Everything on the EEG side and in training is as 5A section 5 (NEMAR download and `phase4_prepare_subject.py`,
window [-0.1, 0.8) s, 250 Hz, 63 channels, `trial_zscore`, Ledoit–Wolf MVNN, Conformer, linear image head, loss,
augmentation, epochs, patience, checkpoint rule, evaluation code with Phase 3 hashes). Training stays single-trial.

## 6. Environment
Subject runs and the pilot: identical to 5A, from `kaggle/requirements_phase5.txt` **unchanged** (D5; SHA-256
`86d15201c5d967cac575ec219d8cc055e202431513d21c1087142900f196a389`, checked by `run_phase5b.read_pins`). Cache build only:
`open_clip_torch==4.3.0` (the file's `#cache` pin) with the 5A constraints file and `timm` logging.

## 7. One run (`scripts/run_phase5b.py`)
A thin wrapper around `run_phase4`, derived from `scripts/run_phase5.py` (5A) with the smallest possible diff; it
imports the frozen `run_phase5` only for the 5A `h14b11mean` hashes. Differences from 5A: the variant table comes from
`configs/phase5b/*.yaml` ({V3, V4, V5}, plus V2 for `--pilot` only); the cache check is against section 4.6 (V2: 5A
section 4.6); the run asserts **4,534,545** trainable parameters at startup and on the logged `params=` line, and
records `trainable_params`, the config file and its SHA-256, and the Kaggle account (`--kaggle-account`, the
notebook's required `KAGGLE_ACCOUNT`; also stored in `phase5b_gates.json` by the cache build); a finished run counts as
complete (skipped on resume, "ok" in the status grid) only if its `best.pt` exists and matches the recorded SHA-256
(the Phase 4 check alone accepts a missing `best.pt`); tags `phase5b-frozen` / `phase5b-go`; outputs go to
`results/phase5b/sub-XX/<variant>_s42/`, the pilot to `results/phase5b/pilot/`. The 5A per-step time guard
(`TIME_LIMIT_H = 11.0`; worst case 1.5 h per preparation, 1.1 h per run) is kept unchanged in
`kaggle/neurovision_phase5b.ipynb` (derived from `kaggle/neurovision_phase5.ipynb`).

## 8. Pilot gate (before `phase5b-go`)

1. **Cache gate:** G1–G4 passed and recorded; all four files of each of the three new caches match section 4.6, and
   their `cache_info.json` records passed gates G1–G3, the pooling check and N = 16,740; `h14b11mean` matches 5A
   section 4.6. No b32q read-back here: the build read every cache back against b32q before its hashes were recorded,
   and section 4.6 pins those bytes (`phase5b_aggregate.cache_gate_problems`).
2. **Wrapper-equivalence gate (D3):** sub-01 **V2** (seed 42, frozen `h14b11mean` cache) run through `run_phase5b.py`
   at `phase5b-frozen` must reproduce the 5A sub-01 V2 run (`phase5_master_runs.csv`, required equal to tag
   `phase5-results`) with **Δ = 0 exactly on all 9 metrics**: `sig_avg_r1`, `sig_avg_r5`, `sig_avg_r10`, `sig_avg_mrr`,
   `emb_avg_e2i_r1`, `one_repeat_k1_r1`, `all_trials_e2i_r1`, `best_val_mrr`, `best_epoch`, at the precision stored in
   `phase5_master_runs.csv`. It must also pass the run checks (commit, Batch, pins, config = B1 on `h14b11mean`,
   eval-script hashes, `params=4,534,545`), the preprocessing manifest and the trial counts. **Reported, not gated:**
   `best_pt_sha256` vs 5A (`805cc99e…`). Written to `results/phase5b/pilot/pilot_report.{md,json}`. Never analysed.
3. **Smoke check (local, `tests/test_phase5b.py`):** a synthetic 1-epoch run for each of V3, V4 and V5 through the
   wrapper with a small 1280-D cache completes, saves an image head of input width 1280 and logs 4,534,545 parameters.

Pass → `git tag -a phase5b-go` on the same commit, pushed. **Any non-zero Δ → no `phase5b-go`**: diagnose, fix, and
re-freeze under a new tag name (D3). Infrastructure failures before the run completes (quota, timeouts) → re-pilot at
the same tag.

## 9. Pre-specified analysis (`scripts/phase5b_aggregate.py`)

The statistics are those of 5A, imported from `scripts/aggregate_phase5.py` (`deltas`, `sign_flip_p`,
`wilcoxon_pratt`, `bca_ci`, `reading`) and `scripts/aggregate_phase4.py` (`paired_test`, `holm`), not copied.

- **Primary endpoint:** all-repeats signal-averaged R@1 (`sig_avg_r1`). n = 10 subjects, seed 42.
- **Primary contrasts:** P1 = V2 − V4, P2 = V2 − V3, P3 = V5 − V1. Each is a two-sided paired t-test across subjects
  (df = 9), **Holm across P1–P3**, α = 0.05. Also reported: mean Δ, d_z, 95% t-CI, wins out of 10.
- **Robustness (same as 5A, `sig_avg_r1` only):** exact sign-flip permutation test of the mean Δ; exact Wilcoxon
  signed-rank with Pratt zeros; 20,000-resample BCa bootstrap 95% CI of the mean Δ (seed 1). Holm across P1–P3 for each
  of the two tests. Not run on any other metric.
- **Descriptive only (no p-values):** D1 = V4 − V5; the 2 × 2 interaction `(V2 − V3) − (V4 − V5)` per subject and as
  mean ± SD; for all 12 metrics (`sig_avg_r1`, `sig_avg_r5`, `sig_avg_r10`, `sig_avg_mrr`, `emb_avg_e2i_r1`,
  `one_repeat_k1_r1`, `all_trials_e2i_r1`, repeat-curve R@1 at k = 2, 5, 10, 20, 40) and `best_val_mrr`: mean ± SD per
  configuration (V1–V5), per-subject values, mean Δ ± SD and wins/losses/ties for P1–P3, D1 and the interaction; the
  per-subject paired plot.
- **Interpretation rules:** claims stay hedged ("consistent with"). A non-significant contrast is reported as **"no
  evidence of a difference"**, never as equivalence (no TOST is pre-specified). P3 is described with the D7 wording,
  verbatim. Phase 5B results do not re-open or re-correct the 5A family.
- **Validation before analysis** (refuses to run on any failure): all 30 runs valid at the `phase5b-frozen` commit,
  clean, checked out as `phase5b-go`; every run logged and recorded `params=4,534,545`; every run record names its
  `configs/phase5b/` file with the committed SHA-256; caches equal section 4.6; evaluation-script hashes equal Phase 3;
  pins file SHA-256 as D5; environment identical across runs; configs differ from the B1 rebuild only in the allowed
  keys; validation-concept hash equal for every subject; no other run folder; the 5A comparator CSVs equal tag
  `phase5-results`; a passed pilot report exists at the `phase5b-frozen` commit.
- **Outputs** (`results/phase5b/summary/`): `phase5b_master_runs.csv` (50 rows), `phase5b_repeat_curve.csv`,
  `per_subject_<metric>.csv`, `summary_by_config.csv`, `contrasts.csv`, `robustness.csv`, `descriptive_deltas.csv`,
  `interaction_per_subject.csv`, `paired_sig_avg_r1.{png,pdf}`, `validation_report.txt`, `summary.md`.

## 10. Explicitly out of scope for Phase 5B
No other layers, no sweep, no post-`ln_post` patch mean (`pool_type='avg'`), no attention or learned pooling, no
trainable adapters, no projection of 1280-D targets to 1024-D, no extra seeds, no hyperparameter changes, no
multi-repeat training. Any later exploration is labelled exploratory and never used to pick a confirmatory
configuration.

## 11. Compute and people

Measured Phase 5A timings (run records, all 20 runs): V2 per run 2,308–3,077 s (median 2,970 s); the slowest V2 run
(sub-01, 60 epochs, the epoch cap) took **3,077.3 s**. Data-load overhead: ≤ 646 s before a batch's first run
(setup, smoke tests, first subject's preparation) and ≤ 550 s per further subject. Worst case per batch (every run
at 3,077.3 s, every overhead at its maximum):

| Account | Subjects | Runs | Worst case |
|---|---|---|---|
| `sainikshithreddy` | cache build, pilot | — | ≈ 0.5 h + ≈ 1.1 h |
| `sainikshithreddy` | sub-01, sub-02 | 6 | 5.47 h |
| `sainikshithreddy` | sub-03, sub-04 | 6 | 5.47 h |
| `rajojisaranya` | sub-05, sub-06, sub-07 | 9 | 8.19 h |
| `csrinidhi` | sub-08, sub-09, sub-10 | 9 | 8.19 h |

Every batch is under 9.5 h and inside the 11 h time guard. (The same formula gives 7.48 h for the 5A sub-01…04 batch,
which actually took 6.96 h.) The 9-run batches stay under 9.5 h unless training is about 17% slower per epoch than the
slowest 5A V2 run.

**Reruns (D4, pre-registered):** (1) same-account resume per 5A (attach the latest committed version; valid runs are
skipped by the wrapper). (2) After **2 failed attempts** of a batch on its account, or **quota exhaustion** on it, a
standby account (`dilipili`, `sarampallivamshith`) takes it over. A failed attempt is a committed version that ends in
an error; a clean time-guard stop is a resume, not a failure. (3) Finished subjects (every run with a valid
`run_record.json` and matching checkpoint hash) are kept; only unfinished subjects are rerun, at the **exact
`phase5b-go` commit**. Within an unfinished subject, the standby keeps a finished run only if the original version's
output is attached and the run's `run_record.json` and `best.pt` SHA-256 verify; otherwise the whole subject is rerun
(the notebook moves it aside; section 14). (4) Every rerun (who, which subjects, why, Kaggle version) is logged in
`docs/PHASE5B_ROSTER.md`. Each person runs only on their own Kaggle account. Every `run_record.json` (and the cache
build's `phase5b_gates.json`) records the account entered in the notebook (`KAGGLE_ACCOUNT`, required, no default);
the roster lists it as "recorded" and, separately, as "verified on version page" once checked against the Kaggle
version. Slots live in the roster, a separate file, so they can change without touching this frozen plan.

## 12. Order of operations
1. Plan (this file), then implement the new files: `scripts/phase5b_build_cache.py`, `scripts/phase5b_smoke_tiny_vit.py`,
   `scripts/run_phase5b.py`, `scripts/phase5b_aggregate.py`, `configs/phase5b/*.yaml`,
   `kaggle/neurovision_phase5b_cache.ipynb`, `kaggle/neurovision_phase5b.ipynb`, `tests/test_phase5b.py`,
   `docs/PHASE5B_ROSTER.md`, `scripts/phase5b_frozen_check.py`. Run the tests locally and the section 1 frozen check.
   Commit and push (not tagged); note the full commit SHA.
2. **Cache build + gates** (`sainikshithreddy`, Batch run, logs kept) at that SHA; G1–G4 pass; publish the three caches
   (D6); fill in section 4.6 and `PHASE5B_CACHE_SHA256`; commit `results/phase5b/cache/` (`git add -f`).
3. **`phase5b-frozen`:** commit; check that the build code equals the frozen code
   (`git diff <build-sha> phase5b-frozen -- scripts/phase5b_build_cache.py scripts/phase5b_smoke_tiny_vit.py
   kaggle/neurovision_phase5b_cache.ipynb` prints nothing); tag; push.
4. **Pilot** (section 8). Pass → **`phase5b-go`** on the same commit, pushed.
5. **30 runs**, after the **Sat 26 Dec 2026 05:30 IST** quota reset, in the four batches of section 11.
6. Zips sent to `sainikshithreddy`, and **all 30 `best.pt` files backed up** with their SHA-256s.
7. Extract the zips (`results/phase5b/` only); `python scripts/phase5b_aggregate.py --phase5b-root results/phase5b
   --expected-tag phase5b-frozen` → **PASS**; commit; tag **`phase5b-results`**.

**Cutoff:** if `phase5b-results` is not reached by **29 Dec 2026**, preprint v1 ships with Phases 4 + 5A only; Phase 5B
goes into v2, and the TMLR submission waits for Phase 5B.

## 13. Escalation
As 5A section 13. Any cache-hash or parameter-count mismatch on a subject run stops that subject. Runs are never
edited, deleted or rerun to change a result; the only reruns are those of section 11 (D4).

## 14. Open items
- Remaining weekly GPU quota on `sainikshithreddy` for the cache build and pilot before the 26 Dec reset (checked in
  the Kaggle UI).

Resolved on 2026-12-22 (binding from `phase5b-frozen`):
- **(a) Standby takeover of a partly finished subject:** the standby keeps a finished run only if the original
  version's output is attached and its `run_record.json` and `best.pt` SHA-256 verify; otherwise the whole subject is
  rerun. Implemented: `run_phase5b.validate_run` (requires `best.pt` to exist and match), and
  `run_phase5b.restored_subject_problems` in the notebook's restore cell (any restored run that does not verify moves
  the whole subject to `/kaggle/working/invalid_restore/`, so it is rerun from preparation).
- **(b) Counting "2 failed attempts" (D4):** a failed attempt is a committed version that ends in an error. A clean
  time-guard stop is a resume, not a failure.
- **D6 attribution text:** final text in D6, verified.
- **Kaggle account:** recorded in every `run_record.json` and in `phase5b_gates.json` (`KAGGLE_ACCOUNT`, section 11).
