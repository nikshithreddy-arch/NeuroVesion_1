# Phase 4 plan (DRAFT): 10-subject replication of the Phase 3 ablation (THINGS-EEG2 sub-01…sub-10)

> **Draft working plan.** The final pre-registration deliverable is `docs/PHASE4_PLAN.md`, written later and committed under tag `phase4-frozen`.
> Built so far: `kaggle/phase4_probe.py` (run first) and `scripts/phase4_hash_raw.py`. Everything else below is planned, not built.

## Context

Phase 3 (commit `ea732bf`) ran 8 configs × 3 seeds on **Subject 01 only**, so every claim is within one participant. The mentor-review decision is whether to extend the study for a journal submission. Phase 4 adds Subjects 02–10 (8 configs × seed 42 = 72 new runs). Subject 01 reuses its existing Phase 3 seed-42 runs, giving a balanced n = 10 paired design. Five people run the work in parallel on their own Kaggle accounts, split by subject.

**Hard constraint:** the model, preprocessing, split, MVNN, loss and evaluation logic stay byte-identical to `ea732bf`. Phase 4 only **adds** files, for subject selection, runtime logging and resume. Nothing under `src/` and no existing script or config is edited.

**Version policy (for now):** stop on any mismatch with the Phase 3 environment (Python 3.13, `torch==2.11.0+cu130`, CUDA 13.0, Tesla T4) and on any mismatch with the pinned packages. To be revisited after the probe.

## What the repo shows about how Phase 3 ran

- **Driver:** `scripts/run_ablation.py` → `src/training/ablation.py:run_study` → `src/training/train_alignment.py:run_training`, using `configs/phase3/phase3_study.yaml` (base `configs/phase1_repro.yaml`). Outputs went to `<results>/phase3_controlled_study/<variant>_s<seed>/{test_metrics.json, provenance.json}` and `<checkpoints>/…/{best.pt, mvnn_whitening.npz, history.csv, config.yaml, provenance.json}`. `run_study` injects `best_val_score` into `test_metrics.json` (`ablation.py:222-225`).
- **The Phase 3 Kaggle notebook is not in the repo.** `kaggle/neurovision_study.ipynb` is the Step 4 version. The Phase 3 provenance shows code at `/kaggle/working/repo` (a git clone, `git_dirty=false`), data at `/tmp/processed_wide`, cache at `/tmp/emb/b32q`, and `num_workers=2` (the base value).
- **Raw data never touched Kaggle in Phase 3.** `processed_wide/` was built on the Windows PC from the BIDS root `C:/things_eeg2/sub-01` (layout `C:/things_eeg2/sub-01/sub-01/ses-0X/eeg`, stimuli at `C:/things_eeg2/sub-01/stimuli/`) with `scripts/build_epochs.py --epoch-start -0.2 --epoch-end 1.0 --normalization none`. It was uploaded as the private dataset `neurovision-data` (`scripts/make_kaggle_upload.py`) and cropped at load time by `src/data/epoch_view.py` (view −0.1…0.8 s, `trial_zscore`).
- **Visual cache `b32q`** (CLIP ViT-B/32 QuickGELU + DINOv2 ViT-S/14, 16,740 images): built on Kaggle in Step 2/3 and reused from an attached notebook output. It is keyed by `stimulus_id`, so it is subject-independent. Phase 3 hashes: `image_features.npz 896fa13e…`, `image_metadata.csv df272bfc…`, `cache_info.json b4200df4…`. Only `cache_info.json` exists locally (`../incoming/results/emb/b32q`, hash matches).
- **Core code is subject-agnostic.** Subject selection only needs config keys. The concept split (`split_by_stimulus`, split_seed 42) depends only on the sorted concept set, so every subject gets the same 83 validation concepts.
- **Config equivalence, verified.** Rebuilding C0/s42 with `ablation.load_study` + `build_variant_config` reproduces the archived Phase 3 `config.yaml` (`../1.local_archive/C0_s42_ckpt_backup.zip`). The only differences are `processed_dir`, `embeddings_dir`, `training_zip`, `checkpoint_dir`, `results_dir` and the runtime-added `eeg_model.ch_names`.
- **Per-session preprocessing is byte-identical, from reading the code.**
  - `build_epochs.py` writes one independent `{sub}_{ses}_{split}_{eeg.npy, meta.csv, info.json}` triple per subject × session × split (`:151-162`).
  - There is no shared manifest or index file. Lists are reset per session and split; recordings come from a sorted glob; each BDF is processed independently.
  - `trial_idx` restarts at 0 in each file (`:150`). There is no randomness or caching.
  - So four `--sessions ses-0N` calls produce the same files as one call. Test 2b checks this on fake data.
- **Phase 3 metric mapping** (`../1.local_archive/finalize_phase3_archive.py`):
  - `sig_avg_r1/r5/r10` = `signal_averaged.all_repeats.recall@k × 100`
  - `sig_avg_mrr` = `all_repeats.mrr`
  - `emb_avg_e2i_r1` = `metrics.e2i_recall@1 × 100`
  - `one_repeat_k1_r1` = `curve["1"].recall@1 × 100`
  - `all_trials_e2i_r1` = `metrics.trial_e2i_recall@1 × 100`
  - `best_val_mrr` = `best_val_score`
  - Rounding: 4 dp for percentages, 6 dp for MRR.
- **Raw source:** NEMAR `nm000232` v1.1.1 (THINGS-EEG2 BIDS BDF, about 241.5 GB, so roughly 24 GB per subject). Anonymous access via `https://data.nemar.org/nm000232/v1.1.1/` (`manifest.json`) or `s3://nemar/nm000232/` (`--no-sign-request`). The exact paths are to be confirmed by the probe.

## Deliverables (all new files; nothing existing is modified)

### 0. Built now
- `kaggle/phase4_probe.py`: a standalone Kaggle CPU-only cell (see "Order of operations", step 1).
- `scripts/phase4_hash_raw.py`: hashes the raw files Phase 4 downloads, from a local BIDS copy. It finds the BIDS root itself and stops if 0 files match. Output: CSV `relpath,size_bytes,sha256,sha256_lf`.

### 1. `docs/PHASE4_PLAN.md` (pre-registration, committed under tag `phase4-frozen` before any new-subject run)
- **Frozen code:** the doc names the tag **`phase4-frozen`** and **never contains a commit SHA**, because a file can't contain its own commit's SHA. The resolved SHA (`git rev-parse phase4-frozen^{commit}`) is recorded in `pilot_report.md`, in `validation_report.txt` and in every `run_record.json`. A second tag, `phase4-go`, is created on the **same** commit only after the pilot passes.
- **Boxed warning at the top of the runbook:**
  > **Always run with Save Version → Save & Run All (Commit). Never run the subjects interactively.** Only a committed version keeps `/kaggle/working` (results, checkpoints, logs). An interactive session loses everything when it stops or times out. To resume, attach the previous *committed version* as input.
- **Design:** subjects 01–10.
  - Sub-01 = the Phase 3 seed-42 rows of `master_runs.csv`, read-only. The pilot re-run is never analysed.
  - Configs C0, A1, A3, B1, B2, C2, D2, D3 come from `configs/phase3/phase3_study.yaml` unchanged.
  - Seeds: training 42, split 42, MVNN 0, eval 42.
- **5-person split** (names to fill in):
  | Person | Subjects |
  |---|---|
  | P1 | sub-02, sub-03 |
  | P2 | sub-04, sub-05 |
  | P3 | sub-06, sub-07 |
  | P4 | sub-08, sub-09 |
  | P5 (aggregator) | pilot + sub-10 + aggregation |
- **Pre-specified analysis.**
  - Primary endpoint: all-repeats signal-averaged R@1.
  - Per config: mean ± sample SD across 10 subjects, for every metric.
  - Seven two-sided paired t-tests (df = 9), C0 vs each ablation, with Δ = ablation − C0. Holm correction across the 7 tests, α = 0.05.
  - Effect sizes: paired d_z = mean(Δ)/SD(Δ), the 95% t-CI of mean Δ, and wins (n/10).
  - Secondary metrics (R@5, R@10, MRR, emb-avg R@1, k = 1 R@1, all-trials R@1, repeat curve): the same tests, Holm within each metric, labelled secondary.
  - Per-subject values for every metric are always reported.
  - No inferential analysis on an incomplete 10 × 8 matrix; descriptive output only, marked INCOMPLETE.
  - Claims stay hedged (C0 vs D2 and the fusion gain are expected to be small).
- **Runbook:** Kaggle settings, resume procedure, disk and time budget (below), unknowns.

### 2. `scripts/run_phase4.py`: one run, CLI wrapper
`python scripts/run_phase4.py --subject 02 --config C0 [--seed 42] --processed-dir … --embeddings-dir … --results-root results/phase4 --checkpoint-root checkpoints/phase4 [--dry-run] [--synthetic --epochs N --allow-dirty]` (the last group is for local tests only).

- **Config.**
  - Map C0 → `C0_conformer_anchor`, and so on.
  - Build it with `ablation.load_study` + `load_config(base)` + `build_variant_config(...)`, the exact Phase 3 path.
  - Override **only** an allow-list: `dataset.{subject, subjects, bids_root, stimuli_dir, stimuli_tsv, training_zip=None, training_images_dir, test_images_dir, processed_dir, embeddings_dir}`, `training.checkpoint_dir`, `retrieval.results_dir`.
  - Assert in code that nothing else changed.
- **Guards before training.**
  - Visual-cache SHA-256s equal the Phase 3 constants.
  - Processed meta-CSV hashes equal the subject's `preprocessing_manifest.json`.
  - Git commit recorded and tree clean.
  - Existing completed runs in the subject folder were made with the same commit.
- **Run.**
  - `train_alignment.run_training(cfg)` into a staging dir `results/phase4/sub-XX/.staging/<run_name>/`.
  - Inject `best_val_score = res["best_score"]` exactly as `run_study` does.
  - Write `run_record.json` with:
    - subject, config ID, variant, seed, run_name
    - UTC start/end, wall-clock seconds, epochs trained, best epoch, best val MRR
    - GPU name, driver and memory
    - Python, torch, CUDA, cuDNN, torch_geometric, mne, numpy, scipy, pandas versions
    - git commit, dirty flag and tag; Kaggle run type
    - SHA-256 of `best.pt` and `mvnn_whitening.npz`
    - cache hashes, a hash of the resolved config, and status
  - Also save copies of `history.csv` and `config.yaml`, plus `run.log`.
  - Atomically rename the staging dir to **`results/phase4/sub-XX/<variant>_s<seed>/`** (the Phase 3 run-name convention; the seed suffix keeps resume from confusing seeds).
- **Checkpoints:** `checkpoints/phase4/sub-XX/<run_name>/`. Persisted on Kaggle, outside the zip.
- **Resume.** A run is skipped if it has a valid `run_record.json` (status ok), a parseable `test_metrics.json` with the required keys, a `provenance.json`, a matching seed/subject/variant, and a matching `best.pt` SHA when the checkpoint is present. Otherwise:
  - a half-finished staging dir is moved to `.invalid/` (not deleted) and the run starts over;
  - every attempt, including failures with their traceback, is appended to `attempts.csv` and `<run>.error.txt`;
  - completed runs are never deleted.

### 3. `scripts/phase4_prepare_subject.py`: download → preprocess → delete raw
- **Per session `ses-01…04`:**
  1. Download only `sub-XX/ses-YY/eeg/*_task-{train,test}*_{events.tsv,eeg.bdf}` (plus `stimuli/stimuli.tsv` once) into `/tmp/nv/raw`, using the method and paths the probe confirms (HTTPS manifest preferred, S3 fallback). Verify sizes and checksums against the manifest.
  2. **Hash every downloaded file** (SHA-256, LF-normalised hash for `.tsv`) into `preprocessing_manifest.json → raw_files[]`, using the same matching and hashing rules as `scripts/phase4_hash_raw.py`.
  3. Run the **unchanged** `scripts/build_epochs.py --subjects sub-XX --sessions ses-YY --epoch-start -0.2 --epoch-end 1.0 --normalization none --processed-dir /tmp/nv/processed_wide` (byte-identical to one multi-session call; see above).
  4. Delete that session's raw files.
- **`results/phase4/sub-XX/preprocessing_manifest.json`** also records:
  - timings and `df -h`
  - SHA-256 of every `*_meta.csv`, `*_info.json` and `*_eeg.npy`
  - trial counts; number of test images and repeat range
  - the 83 validation concepts and their hash (must equal sub-01's)
  - mne, scipy and numpy versions
- **On resume** (data rebuilt in a new session): the rebuilt processed hashes must equal the stored ones.

### 4. `kaggle/neurovision_phase4.ipynb`: users edit only `SUBJECTS = [...]`
1. **Instructions:** the boxed **Save Version → Save & Run All** warning comes first. Then: Add Input `neurovision-b32q-cache`; GPU T4 ×1; Internet ON; to resume, attach the previous committed version.
2. **`SUBJECTS = ["sub-02", "sub-03"]`**, followed by fixed constants (do not edit).
3. **Preflight, stopping with a banner message on any failure:**
   - **First check, before anything else (no clone, no pip install):** `KAGGLE_KERNEL_RUN_TYPE`. In **Interactive** mode, stop immediately: *"Interactive session: outputs will not persist. Use Save Version → Save & Run All."*
   - GPU is a Tesla T4.
   - Internet works (github.com and NEMAR).
   - Python 3.13 / `torch==2.11.0+cu130` / CUDA 13.0, otherwise **stop**.
   - Print `df -h`; stop if `/tmp` has < 20 GB free or `/kaggle/working` < 3 GB.
   - `SUBJECTS` is valid (`["sub-01"]` = pilot mode; sub-01 mixed with others is an error).
4. **Clone:** shallow-clone into `/tmp/nv_repo` at `phase4-frozen` (pilot) or `phase4-go` (subjects). Both tags must resolve to the same SHA, and the tree must be clean.
5. **Install** the pinned packages from `kaggle/requirements_phase4.txt` with a constraints file. Verify them, otherwise stop. Log `pip freeze`, `nvidia-smi` and environment info to `/kaggle/working/logs/`.
6. **Visual cache:** find it under `/kaggle/input` and verify the 3 Phase 3 SHA-256s, otherwise stop. No re-extraction.
7. **Restore** valid runs, checkpoints and manifests from any attached previous version. Print a subjects × 8 status grid.
8. **Smoke tests:** `pytest -q -m "not slow"` on the Phase 3 and Phase 4 test files.
9. **Main loop, per subject:**
   - Skip the subject if all 8 runs are valid.
   - Otherwise prepare the subject, then run C0, A1, A3, B1, B2, C2, D2, D3 in order, skipping valid runs. Each run goes through `run_phase4.py` and is final as soon as it finishes.
   - **Time guard:** before each step, stop cleanly if elapsed time + the step's worst case (prep 1.5 h, A3 2.25 h, others 1.1 h) exceeds 11.0 h.
   - Delete `/tmp` data after each subject.
   - **Pilot mode:**
     - Run sub-01 / C0 / s42 only, into `results/phase4/pilot/`.
     - **Print the SHA-256 of every downloaded sub-01 raw file** and the resolved `phase4-frozen` SHA. Save the hashes to `results/phase4/pilot/sub-01_raw_sha256.csv` (same format as `phase4_hash_raw.py`).
     - Run `aggregate_phase4.py --pilot-check`.
     - Do a download-only check of the sub-02 paths (list and sizes, no training).
10. **Finish:** print the status grid and what is left. Zip `results/phase4/` plus `logs/` (no checkpoints).

### 5. `kaggle/requirements_phase4.txt`
- **Asserted, not installed:** Python 3.13.16, `torch==2.11.0+cu130`, CUDA 13.0, Tesla T4 (from `reproducibility_manifest.json`).
- **Installed with exact pins:** `torch_geometric==<X>`, `mne==<Y>`, as resolved by the probe. Phase 3's torch_geometric version is unrecoverable; this is a documented deviation.
- numpy, scipy, pandas, PyYAML are pinned to the image's versions from the probe, and asserted.
- A separate local section for aggregation and tests (pandas, numpy, scipy, pytest, edfio).

### 6. `scripts/aggregate_phase4.py`
- **Inputs:** `--phase4-root results/phase4`, `--phase3-csv results/phase3_final/master_runs.csv` (sub-01 seed-42 rows) plus the repeat-curve CSV, and **`--expected-tag phase4-frozen`** (resolved to a SHA, which is printed at the top of `validation_report.txt`).
- **Validation (the analysis refuses to run on any failure):**
  - all 72 runs ok, seed 42
  - all runs on the one commit the tag resolves to, not dirty
  - cache and eval-script hashes (`30c3ce…`, `4ef8ad…`) equal Phase 3
  - Tesla T4 and identical environment versions everywhere
  - configs differ from the rebuild only in allow-listed keys
  - per-subject validation-concept hash equal to sub-01's
  - Kaggle run type `Batch`
- **Metric mapping:** one function with the `finalize_phase3_archive.py` formula, used for sub-01 and the new runs alike.
- **Outputs** (`results/phase4/summary/`):
  - `phase4_master_runs.csv` (80 rows), `phase4_repeat_curve.csv`
  - `per_subject_<metric>.csv`, `summary_by_config.csv`
  - `paired_tests.csv` (Δ, SD, 95% CI, t(9), p, Holm p, d_z, wins, family)
  - `validation_report.txt`, `summary.md`
  - LaTeX fragments using `\ms{}{}` / `\best{}{}` (`paper/NeuroVision_Section_VI_Results.tex:4-5`): primary, secondary, paired-tests and per-subject R@1 tables. Not wired into the paper.
- **`--pilot-check <dir> [--local-raw-hashes sub01_local_raw_sha256.csv]`:**
  - Evaluates the pilot gate and writes `pilot_report.md` (resolved SHA, run type, GPU, versions in the header).
  - Compares raw hashes per file (`sha256`, and `sha256_lf` for `.tsv`). This is reported, not gating.

### 7. `tests/test_phase4.py` (CPU, no real data)
- Subject and config-ID parsing.
- Config equivalence for all 8 variants (plus the archived C0 config, `data`-marked).
- Resume validity cases; atomic finalize; the attempts ledger.
- Metric mapping; Holm, d_z and the t-test on fixed vectors; LaTeX formatting.
- A synthetic end-to-end wrapper run.
- **2b. Per-session byte identity:** the fake-BIDS fixture from `tests/test_real_data_path_integration.py`, extended to 2 sessions. Build once as one multi-session call and once as two `--sessions` calls; assert every `*_eeg.npy`, `*_meta.csv` and `*_info.json` is byte-identical. Needs `edfio` (installed in `../.venv`).

## Order of operations
1. **Probe first:** paste `kaggle/phase4_probe.py` into a new Kaggle notebook (**Accelerator None**, Internet ON; uses no GPU quota). It prints:
   - the `manifest.json` schema, and the exact paths and sizes for sub-01 and sub-02
   - the file types under `sub-01/ses-01/eeg/`
   - download speed (HTTPS and S3)
   - the image's Python/torch/CUDA/numpy/scipy/pandas versions
   - the torch_geometric/mne versions pip would resolve

   Afterwards, revisit the version policy and pin X and Y.
2. **Implement deliverables 1–7 locally;** run the tests and verification steps 1–4.
3. **Cache dataset:** P5 publishes `neurovision-b32q-cache` (private, hash-checked) and shares it with P1–P4.
4. **Freeze:** commit, tag `phase4-frozen`, push. No SHA in any file. Check that the repo is public.
5. **Pilot (P5):**
   - Run `SUBJECTS = ["sub-01"]` with Save & Run All.
   - Locally, run `python scripts/phase4_hash_raw.py C:/things_eeg2/sub-01 --subject sub-01 --out sub01_local_raw_sha256.csv`.
   - Run `aggregate_phase4.py --pilot-check … --local-raw-hashes …`.
   - Pass → tag `phase4-go` on the same SHA. Fail → fix, re-freeze with a new tag, re-pilot.
6. **P1–P5 run their subjects** (Save & Run All, about one session per subject, resume by attaching the previous version) and send the zips to P5.
7. **P5 aggregates** with `--expected-tag phase4-frozen` and reviews `validation_report.txt`.

## Pilot (Subject 01 / C0 / seed 42 with the new scripts, compared with Phase 3 `C0_conformer_anchor_s42`)
The pilot downloads sub-01 from NEMAR and rebuilds it on Kaggle, so it tests the full Phase 4 path.

**Pass requires all of the following:**
- Exactly 63,480 train / 3,360 val / 16,224 test trials, and identical 83 validation concepts.
- The 8 rebuilt `*_meta.csv` match the Phase 3 manifest SHA-256s (raw or after LF→CRLF conversion).
- The resolved `config.yaml` equals the archived Phase 3 one apart from allow-listed paths.
- Signal-averaged R@1 within ±2.0 pp of 27.50%, and best val MRR within ±0.01 of 0.13362.

**Reported, not gating:**
- best epoch (57) and all other metrics
- checkpoint SHA equality
- **raw-file SHA-256: NEMAR download vs your local copy**
- if `neurovision-data` is attached: the difference between the rebuilt and Phase 3 EEG arrays

## Verification
1. **Core identity.** `git diff --exit-code ea732bf phase4-frozen -- src/ configs/phase1_repro.yaml configs/phase3/ scripts/build_epochs.py scripts/run_ablation.py scripts/evaluate.py` is empty. `git diff --name-status ea732bf phase4-frozen -- src scripts configs kaggle tests` lists only `A` (added) files. The eval-script hashes in every run's provenance equal Phase 3's. The paper scripts `scripts/generate_paper_tables.py` and `scripts/audit_paper_numbers.py` will also show up as added files. They are outside the training and evaluation path.
2. **Config equivalence:** unit test, the aggregator check for all 72 runs, and the pilot check against the archived config.
   - **2b.** Per-session byte identity (test above).
3. **Local tests:** `../.venv/bin/python -m pytest -q -m "not slow"`. pytest, scikit-learn and edfio are installed in `../.venv`.
4. **Aggregator self-test against Phase 3:**
   - Its mapping, applied to the 24 archived Phase 3 `test_metrics.json` files, must reproduce `master_runs.csv` exactly.
   - Its summary over the 3 Phase 3 seeds must reproduce the CSV means and SDs.
5. Probe → pilot gate → per-subject manifest checks → validation report all green.

## Runbook: disk and time budget

| Item | Value |
|---|---|
| Training per subject (8 configs, seed 42) | **~7 h**, measured in Phase 3: Conformer-family runs 24–50 min, A3 85–110 min, ~50 s/epoch on T4 |
| Download + preprocessing per subject | **~1 h** (the pilot confirms this) |
| Sessions | **About one 12-h Save & Run All per subject** (time guard at 11 h; resume by attaching the previous version) |
| Per 2-subject person (P1–P4) | **~15–18 GPU-h**, inside the ~30 h/week Kaggle quota |
| P5 | pilot (~2 h) + sub-10 (~8 h) + aggregation (local) |
| Total | ~70–80 GPU-h |
| Raw download | about 6 GB per session (about 24 GB per subject), deleted after the session is built (`/tmp`) |
| `processed_wide` per subject | about 6.3 GB (train ≈ 5.05 GB, test ≈ 1.23 GB) (`/tmp`) |
| Peak `/tmp` | about 12.5 GB; threshold 20 GB free |
| Visual cache / repo + pip | 60 MB / < 0.3 GB |
| `/kaggle/working` per subject | checkpoints about 140 MB; results and logs < 5 MB |
| Build RAM | about 4–5 GB |

## Unknowns / open items
- NEMAR paths, the `manifest.json` schema, per-subject size and download speed. Resolved by the probe.
- Kaggle `/tmp` and `/kaggle/working` capacity (`df -h` in the probe and the notebook).
- MNE preprocessing time on Kaggle CPUs (pilot).
- Phase 3's torch_geometric version (unrecoverable) and the Windows mne, scipy and numpy versions used for sub-01. To be documented as a limitation.
- Which Kaggle notebook output holds `emb/b32q/image_features.npz` (`896fa13e…`).
- Whether `neurovision-data` still exists; whether the current Kaggle image still matches Phase 3.
- `C:/things_eeg2` was not visible from WSL (`/mnt/c/things_eeg2` missing). The local hash script must run wherever that copy now lives.
- P1–P5 names, Kaggle usernames and per-account GPU quota.

## Pre-existing issue
Resolved: Tables IV/V and 4 text numbers were regenerated from the CSVs by scripts/generate_paper_tables.py; scripts/audit_paper_numbers.py reports 0 mismatches.
