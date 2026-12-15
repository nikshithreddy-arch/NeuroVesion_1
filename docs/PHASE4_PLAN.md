# Phase 4 plan: 10-subject replication of the Phase 3 ablation (THINGS-EEG2 sub-01 … sub-10)

**Pre-registration.** This document, the code that implements it and the pins in `kaggle/requirements_phase4.txt` are
frozen together under the git tag **`phase4-frozen`**, before any new-subject run. The document never names its own
commit: the commit that `phase4-frozen` resolves to (`git rev-parse phase4-frozen^{commit}`) is printed by the
notebook and recorded in `results/phase4/pilot/pilot_report.md`, in every `run_record.json`, and at the top of
`results/phase4/summary/validation_report.txt`. A second tag, **`phase4-go`**, is created on the **same** commit only
after the pilot passes. Subject runs refuse to start unless `phase4-go` exists and equals `phase4-frozen`.

It supersedes `docs/PHASE4_PLAN_DRAFT.md`, which is kept as a working record.

## 1. Purpose and hard constraint

Phase 3 (commit `ea732bf`) ran 8 configurations × 3 training seeds on Subject 01 only, so every claim is within one
participant. Phase 4 adds Subjects 02–10 with the same 8 configurations at training seed 42 (72 new runs). Subject 01
contributes its existing Phase 3 seed-42 runs, which gives a balanced 10 × 8 paired design.

The model, preprocessing, split, MVNN, loss and evaluation code stay **byte-identical to `ea732bf`**. Phase 4 only adds
files (download and preprocessing orchestration, a one-run wrapper, logging, resume, aggregation, tests). Checked by:

```bash
git diff --exit-code ea732bf phase4-frozen -- src/ configs/phase1_repro.yaml configs/phase3/ \
    scripts/build_epochs.py scripts/run_ablation.py scripts/evaluate.py          # must print nothing
git diff --name-status ea732bf phase4-frozen -- src scripts configs kaggle tests  # only A (added) lines
```

Every run's `provenance.json` also records the SHA-256 of `src/evaluation/retrieval.py` and
`src/evaluation/signal_averaged.py`; the aggregator requires both to equal the Phase 3 values in
`results/phase3_final/reproducibility_manifest.json`. The paper scripts `scripts/generate_paper_tables.py` and
`scripts/audit_paper_numbers.py` also appear as added files; they are outside the training and evaluation path.

## 2. Design

| Item | Value |
|---|---|
| Subjects | sub-01 … sub-10 (pre-specified; none is chosen or dropped after seeing results) |
| Sub-01 | the Phase 3 seed-42 rows of `results/phase3_final/master_runs.csv` and `phase3_repeat_curve.csv`, read-only. The pilot re-run of sub-01 is a pipeline check and is **never analysed**. |
| Configurations | C0 `C0_conformer_anchor`, A1 `A1_eegnet`, A3 `A3_gnn_conformer`, B1 `B1_clip_only`, B2 `B2_dino_only`, C2 `C2_mlp_head`, D2 `D2_mvnn_fixed_005`, D3 `D3_no_mvnn`, exactly as in `configs/phase3/phase3_study.yaml` (base `configs/phase1_repro.yaml`) |
| Seeds | training 42, split 42, MVNN 0, evaluation 42 |
| Visual targets | the Phase 3 cache `b32q` (CLIP ViT-B/32 QuickGELU + DINOv2 ViT-S/14), keyed by stimulus, hence subject-independent; the 3 files must match the Phase 3 SHA-256s |
| Checkpoint selection | best validation EEG-to-image MRR (max 60 epochs, patience 15); test metrics are never used for selection |
| Validation split | concept-level, `split_by_stimulus` with split seed 42 over the sorted concept set, so every subject gets the same 83 validation concepts (checked per subject against the pilot's sub-01 hash) |

**Config construction.** `scripts/run_phase4.py` builds each config with the Phase 3 code path
(`src.training.ablation.load_study` + `build_variant_config`) and then overrides only this allow-list:
`dataset.{subject, subjects, bids_root, stimuli_dir, stimuli_tsv, training_zip (None), training_images_dir (None),
test_images_dir (None), processed_dir, embeddings_dir}`, `training.checkpoint_dir`, `retrieval.results_dir`. The code
asserts that no other key differs. Training and evaluation are `src.training.train_alignment.run_training`, called as
`run_study` calls it, including the injection of `best_val_score` into `test_metrics.json`. `eeg_model.ch_names` is
added at runtime by `run_training`, as in Phase 3.

## 3. Data and preprocessing (`scripts/phase4_prepare_subject.py`)

- **Source:** NEMAR `nm000232` v1.1.1 over **HTTPS only**, via `https://data.nemar.org/nm000232/v1.1.1/manifest.json`
  (fields `path`, `size`, `checksum_algorithm`, `checksum`, `bytes_url`, `url`). Anonymous S3 returned 403 in the probe
  and is not used.
- **Files per subject:** the 48 files `sub-XX/ses-0{1..4}/eeg/*_task-{test, train_run-01..05}_{eeg.bdf, events.tsv}`
  plus `stimuli/stimuli.tsv` once (selection rules shared with `scripts/phase4_hash_raw.py`). `task-rest`, the
  BrainVision duplicates (`.eeg/.vhdr/.vmrk`), `sourcedata/` and `derivatives/` copies are ignored. Each session must
  have exactly 12 files, every BDF with its `events.tsv`, otherwise the subject stops.
  `scripts/build_epochs.py` reads nothing else: the events TSVs, the BDFs and `stimuli.tsv` (images are never read
  during preprocessing; the visual cache is precomputed).
- **Per session, one at a time:** download into `/tmp/nv/raw` (resumable HTTP Range, retried with back-off) → verify
  size and the NEMAR git blob SHA-1 (`sha1(b"blob <size>\0" + data)`), with one full re-download on mismatch → record
  SHA-256 (and LF-normalised SHA-256 for `.tsv`) → run the **unchanged**
  `scripts/build_epochs.py --subjects sub-XX --sessions ses-0N --epoch-start -0.2 --epoch-end 1.0 --normalization none`
  with `configs/phase1_repro.yaml` whose dataset paths only are changed (asserted), writing into
  `/kaggle/working/processed/sub-XX/` → delete the session's raw files.
  Per-session calls write the same files as one multi-session call (each subject × session × split is an independent
  file triple; `tests/test_phase4.py` checks byte identity on a fake 4-session subject).
- **`results/phase4/sub-XX/preprocessing_manifest.json`** records: NEMAR manifest SHA-256; every raw file (path, size,
  git SHA-1, SHA-256, LF SHA-256); build command, base-config and `build_epochs.py` SHA-256; every processed file's
  size and SHA-256 (meta CSVs also after LF→CRLF); trial counts (train / val / test), image and concept counts, test
  repeat range; the sorted validation concepts and their SHA-256; Python, mne, scipy, numpy, pandas, PyYAML versions;
  timings, free disk and `df -h`.
- **Structure gate (every subject):** 16,540 pool images, 1,654 pool concepts, 83 validation concepts, 1,571 training
  concepts and 200 test images (Table I). A subject that differs stops before training.
- **Processed data size (estimate).** Each trial is a float32 array of 63 channels × 300 samples (−0.2 to 1.0 s at
  250 Hz), 75,600 B. Sub-01 has 66,840 training-pool trials (63,480 train + 3,360 validation) and 16,224 test trials,
  so its arrays take 5.05 GB + 1.23 GB = **6.28 GB** (5.85 GiB); the meta CSVs and info JSONs add a few MB. Other
  subjects follow the same design and are expected to be similar; each manifest records the actual sizes.
- **Processed data across Kaggle sessions: persist, restore, rebuild only if missing.** A subject usually needs more
  than one 12 h session, so rebuilding its data on resume (with the risk of a non-identical rebuild) is avoided:
  - The processed files are written to `/kaggle/working/processed/sub-XX/`, so a committed version saves them with
    its output (never in the results zip). Their sizes and SHA-256s are in the subject's `preprocessing_manifest.json`.
  - They are kept until the subject's 8 runs are all valid, then deleted. `/kaggle/working` (20 GB) therefore
    normally holds one unfinished subject: about 6.3 GB, plus checkpoints (about 140 MB per subject) and results.
    A build starts only with ≥ 8 GB free there, counting the subject's data already on disk.
  - **Restore:** on resume the notebook copies `processed/sub-XX/` of its `SUBJECTS` from the attached previous
    version. `scripts/phase4_prepare_subject.py` then checks the file set, the sizes and the SHA-256 of **every**
    file, EEG arrays included, against the manifest. If all match, the files are used as they are: nothing is
    downloaded or rebuilt. Every check is appended to the manifest (`restores`: time, source, files, bytes, result,
    problems, commit).
  - **Training copy:** training opens the arrays as memmaps and reads them at random, so, as in Phase 3 (where a
    run reading from `/kaggle/input` spent about 40 min before epoch 2), it reads a copy on the local `/tmp` disk:
    each session copies `processed/sub-XX/` to `/tmp/nv/processed_wide/sub-XX/`, checks the copy in full (sizes and
    SHA-256 of every file) against the manifest and deletes it after the subject's runs. Before each run,
    `scripts/run_phase4.py` checks it against the manifest again (meta/info SHA-256, array sizes).
  - **Rebuild, only if the persisted files are missing** (for example, the previous version was not attached) **or
    fail that check** (they are deleted first). Every rebuilt processed file (meta CSV, info JSON **and** EEG array)
    must be byte-identical to the first build. Otherwise the subject stops, its manifest records the mismatch
    (`rebuilds`, with the reason) and no further run of that subject starts. This is escalated to P5 (section 10).

## 4. Environment (`kaggle/requirements_phase4.txt`, single source of truth)

| Item | Gate | Source |
|---|---|---|
| Python | major.minor **3.13**; the full patch version is logged | Phase 3 ran 3.13.16; the Kaggle GPU probe shows 3.13.16 (3.13.18 was only the CPU image) |
| torch | `2.11.0+cu130` exactly | Phase 3 |
| CUDA | `13.0` (`torch.version.cuda`) | Phase 3 |
| GPU | `Tesla T4` | Phase 3 |
| numpy / scipy / pandas / PyYAML | `2.1.3` / `1.16.3` / `2.3.3` / `6.0.3`, asserted | Kaggle probe |
| mne | `1.13.2`, preinstalled, asserted (not reinstalled) | Kaggle probe |
| torch_geometric | `2.8.1`, installed by pip with a constraints file that freezes every asserted package | pip resolution in the probe |

The notebook checks Python/torch/CUDA/GPU before cloning, then `scripts/run_phase4.py --check-env` checks every pin
after the install, and every real run checks again before training. **Cross-account rule:** torch, CUDA, the GPU and
every pinned package must be identical across all 5 accounts and all runs (the aggregator fails otherwise). A Python
patch-version difference is logged and flagged in `validation_report.txt` but does not fail.

**Kaggle GPU probe (`GPU T4 x2`, `neurovision-b32q-cache` attached).** Everything matched Phase 3: Python 3.13.16,
torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700, Tesla T4 (2 GPUs visible), numpy 2.1.3, scipy 1.16.3, pandas 2.3.3,
PyYAML 6.0.3, mne 1.13.2. NEMAR HTTPS download: 59.3 MB/s. The cache dataset `<owner>/neurovision-b32q-cache`
mounted at `/kaggle/input/datasets/<owner>/neurovision-b32q-cache/`; its 3 SHA-256 prefixes (`896fa13e8ce7`,
`df272bfc1ded`, `b4200df41871`) matched. **Accelerator:** Kaggle offers no `GPU T4 x1`, so runs use `GPU T4 x2` and a
single GPU: the notebook sets `CUDA_VISIBLE_DEVICES=0` (if not already set), and training and evaluation use `cuda:0`
only, as in Phase 3. The GPU count is not part of the gate.

**Documented deviations from Phase 3**
1. Phase 3 recorded neither the `torch_geometric` version (installed at runtime for A3) nor the `mne` version. Phase 4
   pins `torch_geometric==2.8.1` and `mne==1.13.2`. The Phase 3 versions are unrecoverable and are not guessed.
2. Python patch version: 3.13.16 in Phase 3 and on the Kaggle GPU image (the CPU image has 3.13.18, so a patch
   difference is logged and flagged, not failed).
3. Sub-01's Phase 3 data were preprocessed on Windows (unrecorded mne/scipy/numpy versions); Subjects 02–10 are
   preprocessed on Kaggle with the pinned versions. The pilot measures the effect on sub-01 (section 6).
4. Raw data come from NEMAR `nm000232` v1.1.1 instead of the local BIDS copy used for sub-01.
5. Training is not bit-deterministic (`deterministic_algorithms=False`, as in Phase 3); identical seeds and settings
   are documented, bit-identical results are not claimed.

## 5. One run (`scripts/run_phase4.py`) and outputs

```
results/phase4/[pilot/]sub-XX/<variant>_s42/   test_metrics.json, provenance.json, run_record.json, config.yaml,
                                               history.csv, run.log
results/phase4/[pilot/]sub-XX/attempts.csv     every attempt (ok, failed, guard_failed) with UTC times and errors
results/phase4/[pilot/]sub-XX/<run>.error.txt  tracebacks of failed attempts
checkpoints/phase4/[pilot/]sub-XX/<run>/       best.pt, mvnn_whitening.npz, ... (kept in /kaggle/working, never zipped)
processed/sub-XX/                              sub-XX_ses-0N_{train,test}_{eeg.npy,meta.csv,info.json}: 24 files, about
                                               6.3 GB; in /kaggle/working until the subject is complete, never zipped
```

- **Guards before training:** HEAD equals the required tag and the tree is clean; Kaggle run type `Batch`; every
  environment pin; the 3 visual-cache SHA-256s equal Phase 3; the processed files match the subject's preprocessing
  manifest; every completed run of the subject was made with the same commit.
- **Run:** into `.staging/<run>/`; `run_record.json` (written last) holds subject, config, seed, UTC start/end,
  wall-clock seconds, epochs trained, best epoch, best validation MRR, GPU/driver/memory, Python/torch/CUDA/cuDNN and
  package versions, git commit/dirty/tag, Kaggle run type, SHA-256 of `best.pt`, `mvnn_whitening.npz`, `config.yaml`
  and the resolved config, the cache and preprocessing-manifest hashes, the overridden config keys and the command.
  The staging folder is then renamed into place (atomic).
- **Resume:** a run is skipped when `run_record.json` says ok with matching subject/variant/seed/run name,
  `test_metrics.json` parses with all required metrics and repeat-curve points, `provenance.json` has the same seed,
  `config.yaml` and `history.csv` exist, and `best.pt` (when present) matches the recorded SHA-256. Anything else is
  moved to `.invalid/` (never deleted) and rerun. Completed runs are never deleted.

## 6. Pilot gate (sub-01 / C0 / seed 42, rebuilt from NEMAR on Kaggle at `phase4-frozen`)

`scripts/aggregate_phase4.py --pilot-check results/phase4/pilot` writes `pilot_report.md` and `pilot_report.json`.
**Pass requires all of:**
1. the run is complete and valid; commit = `phase4-frozen`, clean tree, run type `Batch`, every pin; cache and
   evaluation-script SHA-256s equal Phase 3;
2. exactly 63,480 train / 3,360 validation / 16,224 test trials;
3. the 8 rebuilt `*_meta.csv` equal the Phase 3 SHA-256s in `reproducibility_manifest.json →
   common_environment.hashes.dataset_manifests` (raw, or after LF→CRLF because Phase 3 was built on Windows);
4. 83 validation concepts, identical to Phase 3's (compared directly when the Phase 3 `processed_wide` is attached,
   otherwise identical by construction because the 4 train meta CSVs are identical);
5. the resolved config equals the Phase 3 config apart from the allow-listed paths (and, when given with
   `--phase3-config`, equals the archived Phase 3 `config.yaml` apart from those paths);
6. signal-averaged R@1 within **±2.0 pp** and best validation MRR within **±0.01** of the Phase 3 C0 seed-42 values
   (read from `master_runs.csv`).

**Reported, not gating:** best epoch and all other metrics vs Phase 3; checkpoint SHA-256 equality; raw-file SHA-256,
NEMAR download vs the local copy (`scripts/phase4_hash_raw.py` CSV via `--local-raw-hashes`); rebuilt vs Phase 3 EEG
arrays when `neurovision-data` is attached; preprocessing timings; the restore/rebuild history.

Pass → tag `phase4-go` on the same commit and push it. Fail for an infrastructure reason (outage, quota) → rerun the
pilot at the same tag. Fail for a code or data reason → fix, commit, freeze under a **new** tag name (pushed tags are
never moved; the notebook constant and `--expected-tag` change in that same commit), re-pilot.

## 7. Pre-specified analysis (`scripts/aggregate_phase4.py`)

- **Primary endpoint:** all-repeats signal-averaged R@1 (`sig_avg_r1`).
- **Descriptive:** per configuration, mean ± sample SD across the 10 subjects for every metric; per-subject values for
  every metric are always reported.
- **Inference:** seven two-sided paired t-tests (df = 9), C0 vs each ablation, Δ = ablation − C0, Holm correction
  across the 7 tests, α = 0.05. Effect sizes: paired d_z = mean(Δ)/SD(Δ), 95% t-CI of mean Δ, wins (n/10).
- **Secondary** (same tests, Holm within each metric, labelled secondary): R@5, R@10, MRR, embedding-averaged R@1,
  one-repeat (k = 1) R@1, all-trials R@1, and repeat-curve R@1 at k = 2, 5, 10, 20, 40.
- **Metric mapping:** one function with the formula of the Phase 3 archive script (percentages × 100 rounded to 4 dp,
  MRR to 6 dp), used for sub-01 and the new runs alike. Applied to the 24 archived Phase 3 `test_metrics.json` files it
  reproduces `master_runs.csv` and `phase3_repeat_curve.csv` exactly, and its 3-seed summary reproduces Tables IV/V
  (`--self-test-phase3`).
- **Incomplete matrix:** no inferential analysis on an incomplete 10 × 8 matrix; descriptive output only, marked
  INCOMPLETE (exit code 2).
- **Claims stay hedged** as in the paper ("suggestive", "consistent with"). C0 vs D2 and the fusion gain are expected
  to be small and are reported descriptively whatever their p-values.
- **Outputs** (`results/phase4/summary/`): `phase4_master_runs.csv` (80 rows), `phase4_repeat_curve.csv`,
  `per_subject_<metric>.csv`, `summary_by_config.csv`, `paired_tests.csv`, `validation_report.txt`, `summary.md`, and
  LaTeX fragments in `latex/` (primary, secondary, paired tests, per-subject R@1) using the paper's `\ms{}{}` /
  `\best{}{}` macros. They are not wired into the paper; any paper update follows the CLAUDE.md rules.

**Validation (the analysis refuses to run on any failure):** all 72 runs valid at seed 42; all on the commit
`phase4-frozen` resolves to, clean, checked out as `phase4-go`, which equals `phase4-frozen`; a passed pilot report at
that commit; cache and evaluation-script SHA-256s equal Phase 3; Tesla T4 and every pin identical across runs; configs
differ from the Phase 3 rebuild only in allow-listed keys (plus the runtime `ch_names`, which must be the 63 expected
channels); every subject's preprocessing manifest passes the structure gate, was built at the same commit with the
pinned versions, has only byte-identical rebuilds, matches the runs' provenance meta hashes, and has the pilot's
validation-concept hash; Kaggle run type `Batch`. Each subject's restore/rebuild history is listed in
`validation_report.txt` (informational: runs cannot use unverified data).

## 8. People

| Person | Kaggle account | Subjects |
|---|---|---|
| P1: (name to fill in) | (to fill in) | sub-02, sub-03 |
| P2: (name to fill in) | (to fill in) | sub-04, sub-05 |
| P3: (name to fill in) | (to fill in) | sub-06, sub-07 |
| P4: (name to fill in) | (to fill in) | sub-08, sub-09 |
| P5, aggregator: (name to fill in) | (to fill in; shares `neurovision-b32q-cache`) | pilot + sub-10 + aggregation |

## 9. Runbook (`kaggle/neurovision_phase4.ipynb`)

> **Always run with Save Version → Save & Run All (Commit). Never run the subjects interactively.** Only a committed
> version keeps `/kaggle/working` (results, checkpoints, logs). An interactive session loses everything when it stops
> or times out. To resume, attach the previous *committed version* as input.

1. Import the notebook (File → Import Notebook). Edit only `SUBJECTS` (your row in section 8; P5's pilot:
   `["sub-01"]`, alone).
2. **Add Input** `neurovision-b32q-cache` (P5 shares it); **Accelerator** GPU T4 x2 (Kaggle offers no x1; the notebook sets `CUDA_VISIBLE_DEVICES=0` and trains on `cuda:0` only); **Internet** On.
3. **Save Version → Save & Run All (Commit)**. The notebook:
   - stops at once unless `KAGGLE_KERNEL_RUN_TYPE` is `Batch` (before cloning or installing anything); checks GPU,
     Python/torch/CUDA, internet (GitHub, NEMAR) and disk (`/tmp` ≥ 20 GB, `/kaggle/working` ≥ 10 GB free);
   - resolves the tags with `git ls-remote`, shallow-clones the public repo at `phase4-frozen` (pilot) or `phase4-go`
     (subjects; must equal `phase4-frozen`) into `/tmp/nv_repo`, checks the commit and a clean tree, prints the SHA;
   - installs the pins, runs `run_phase4.py --check-env`, logs `pip freeze`, `nvidia-smi` and the environment;
   - finds the visual cache under `/kaggle/input` (any mount layout, preferring `neurovision-b32q-cache`), verifies the
     3 Phase 3 SHA-256s and copies it to `/tmp/nv/emb/b32q`;
   - restores runs, checkpoints and logs, and the processed data of its `SUBJECTS`, from an attached previous version
     (it stops if they do not fit) and prints the status grid;
   - runs the smoke tests (`pytest -m "not slow"` on the Phase 3 and Phase 4 test files);
   - per subject: prepares it (section 3: restores the verified persisted data, otherwise downloads and builds),
     copies them to `/tmp` and checks the copy, runs C0, A1, A3, B1, B2, C2, D2, D3 (valid runs are skipped),
     deletes the `/tmp` data; deletes the processed data in `/kaggle/working` once the subject's 8 runs are valid,
     otherwise keeps them for the next session;
   - **time guard:** before each step it stops cleanly if elapsed time + the step's worst case (preparation 1.5 h,
     A3 2.25 h, others 1.1 h) exceeds **11.0 h**;
   - pilot only: prints the resolved `phase4-frozen` SHA and the SHA-256 of every downloaded raw file
     (`results/phase4/pilot/sub-01_raw_sha256.csv`), runs the pilot gate and a list-and-one-file download check of
     the sub-02 paths;
   - finishes with the status grid, the processed data kept for resume, and
     `phase4_results_<subjects>_<time>.zip` (results + logs; no checkpoints, no processed data).
4. Download the zip from the version's Output and send it to P5. If the time guard stopped the run: Add Input →
   Notebook Output Files → that version, Save & Run All again. The unfinished subject's data are restored and
   checked, not downloaded again.

| Budget item | Value |
|---|---|
| Training per subject (8 configs) | about 7 h on a T4 (Phase 3: Conformer-family runs 24–50 min, A3 85–110 min) |
| Download per subject | 4.7–5.2 GB (sub-01 4.692 GB, sub-02 5.243 GB), about 1.2–1.35 GB per session; about 5 min at the probed 16.6 MB/s (CPU image; 59.3 MB/s on the GPU image) |
| Preparation per subject | under 1 h expected (the pilot measures it; budgeted 1.5 h) |
| Sessions | about one 12 h Save & Run All per subject |
| Per 2-subject person (P1–P4) | about 15–18 GPU-h, inside the ~30 h/week quota |
| `/tmp` | raw files of one session (≤ 1.35 GB) at a time + the training copy of the processed data (about 6.3 GB) |
| `/kaggle/working` | processed data about 6.3 GB per unfinished subject (normally one; two if a subject stops with failed runs and the next one starts); checkpoints about 140 MB per subject; results and logs a few MB |
| Resume | copy of about 6.3 GB from the attached version + SHA-256 of every file, instead of a 1.5 h (budgeted) rebuild; the pilot rehearsal measures it |
| Training copy | about 6.3 GB copied to `/tmp` and hashed once per subject and session |
| Version save | a version that keeps processed data saves about 6.3 GB more output after the notebook ends; the pilot measures how long it takes |

## 10. Escalation (stop, do not improvise)

Any of the following stops the affected subject (the notebook reports it at the end) and goes to P5, who records the
decision as a deviation in the Phase 4 report before anything else runs for that subject: an environment mismatch; a
NEMAR file that fails verification twice; a structure-gate failure; a resume rebuild that is not byte-identical;
not enough space in `/kaggle/working`; repeated run failures. Runs are never edited, deleted or rerun to change a result.

## 11. Order of operations

1. Implement and test locally: `../.venv/bin/python -m pytest -q tests/test_phase4.py`, the core-identity `git diff`
   (section 1), and `python scripts/aggregate_phase4.py --self-test-phase3 ../1.local_archive`.
2. P5 shares `neurovision-b32q-cache` (private, 3 files, hash-checked) with P1–P4.
3. Freeze: commit everything, tag `phase4-frozen`, `git push origin <branch> && git push origin phase4-frozen`.
   Confirm the repo is public.
4. Pilot (P5): `SUBJECTS = ["sub-01"]`, Save & Run All. Locally:
   `python scripts/phase4_hash_raw.py C:/things_eeg2 --subject sub-01 --out sub01_local_raw_sha256.csv`, then
   `python scripts/aggregate_phase4.py --pilot-check results/phase4/pilot --local-raw-hashes sub01_local_raw_sha256.csv
   --phase3-config ../1.local_archive/C0_s42_ckpt_backup.zip`.
5. Resume rehearsal (P5, recommended before `phase4-go`, about 20 min): Save & Run All again with
   `SUBJECTS = ["sub-01"]` and the pilot version attached (Add Input → Notebook Output Files). Expected:
   `sub-01: restored 24 processed files ...; Nothing downloaded or rebuilt.`, C0 skipped as valid, the pilot gate
   passes again, and the pilot's `preprocessing_manifest.json` gains a verified `restores` entry. This shows that a
   6.3 GB output is saved, attached and restored before P1–P4 depend on it.
   Pilot passed → `git tag -a phase4-go <sha> && git push origin phase4-go`.
6. P1–P5 run their subjects and send the zips to P5.
7. P5 unzips them into `results/phase4/` and runs
   `python scripts/aggregate_phase4.py --phase4-root results/phase4 --expected-tag phase4-frozen`, then reviews
   `validation_report.txt`.

## 12. Open items

- Names and Kaggle accounts for P1–P4 (section 8).
- The pins first came from a CPU-session probe; the GPU probe (section 4) confirmed them. Every session still
  checks them: a mismatch stops at preflight, before any download.
- Preparation time on Kaggle CPUs (the pilot measures it).
- Whether Kaggle saves and re-attaches a notebook output of about 6.3 GB as expected, and how long the save and the
  restore take (the pilot and its rehearsal measure them). If it does not, a resume falls back to the byte-identical
  rebuild (section 3).
- Whether `neurovision-data` (Phase 3 `processed_wide`) is still available for the optional array comparison.
