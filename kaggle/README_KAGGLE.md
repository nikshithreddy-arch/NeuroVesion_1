# Running Step 1 on Kaggle (free GPU)

Kaggle gives about 30 GPU hours per week, and each notebook run can last up to 12 hours.
One training run takes roughly 7 h on a laptop CPU and about 1 h on a Kaggle GPU (estimate).

## A. On your PC: build the "wide" EEG epochs (once, ~5 min, ~6.3 GB)

```powershell
python scripts/build_epochs.py --config configs/phase1_repro.yaml --epoch-start -0.2 --epoch-end 1.0 --normalization none --processed-dir data/processed_wide
```

## B. On your PC: pack the uploads

```powershell
python scripts/make_kaggle_upload.py
```

This creates `kaggle_upload\neurovision-code.zip` (small) and `kaggle_upload\neurovision-data.zip` (~6 GB).

## C. On kaggle.com: upload two private datasets

For each zip: **Datasets → New Dataset → drag the zip in**.

| Zip | Dataset title |
|---|---|
| `neurovision-data.zip` | `neurovision-data` |
| `neurovision-code.zip` | `neurovision-code` |

Keep both **Private**. Wait until each says it has finished processing; the data one can take a while.
The exact titles don't matter, because the notebook finds the files automatically.

## D. On kaggle.com: create and run the notebook

1. **Code → New Notebook → File → Import Notebook** → choose `kaggle/neurovision_step1.ipynb` from the project.
2. Right panel → **Add Input** → add both datasets (`neurovision-code`, `neurovision-data`).
3. Right panel → **Settings → Accelerator → GPU T4 x1** (P100 is also fine).
4. Optionally run cells 1–5 interactively (about 2 minutes). Cell 2 must print `cuda available: True`, and cell 5's tests must pass.
5. Top right: **Save Version → Save & Run All (Commit) → Save**. It keeps running with the browser closed.
6. When the version finishes (check under **View Active Events** or the notebook's version history), open it, go to
   **Output**, and download `step1_results.zip`. Send it to Claude.

`SEEDS = [42]` (6 runs, about 6 h) is the first pass.

## E. Later: more seeds (resume)

1. In the notebook, **Add Input → Notebook Output Files** → select this notebook's previous version.
2. Change cell 1 to `SEEDS = [43]` (next time `[44]`).
3. **Save & Run All** again.

Finished runs are copied back and skipped, so the final `summary.md` covers every seed.

## If you change the code

Run `python scripts/make_kaggle_upload.py --code`. Then on Kaggle, open the `neurovision-code` dataset → **New Version** → upload the new zip.

---

# Step 2 on Kaggle: image features (after Step 1 finishes)

Step 2 compares the current CLIP ViT-B/32 against B/32 with the QuickGELU fix, ViT-L/14 and ViT-H/14
(`configs/ablations/step2_vision.yaml`). The new image features are built on Kaggle's GPU, so Kaggle needs the images.

1. **On your PC**, pack the images (once, ~0.7 GB) and the updated code:
   ```powershell
   python scripts/make_kaggle_upload.py --stimuli
   python scripts/make_kaggle_upload.py --code
   ```
2. **On kaggle.com:**
   - New Dataset `neurovision-stimuli` ← `neurovision-stimuli.zip`.
   - Open the `neurovision-code` dataset → **New Version** ← the new `neurovision-code.zip`.
3. **Before running:** set `common.preprocessing.view` in `configs/ablations/step2_vision.yaml` to Step 1's
   winner (Claude will do this once the Step 1 results are in), then re-pack and re-upload the code.
4. New notebook → **Import** `kaggle/neurovision_step2.ipynb`. Add Input: `neurovision-code`, `neurovision-data`,
   `neurovision-stimuli`. Settings: **GPU T4**, **Internet ON** (needed to download the CLIP weights).
5. **Save Version → Save & Run All (Commit).** Download `step2_results.zip` from Output when it finishes.

Feature caches are saved in the output (`emb/`). For more seeds, attach the previous output as an input and
both the caches and the finished runs are reused.

---

# Step 3 and later: one notebook for every study

`kaggle/neurovision_study.ipynb` runs any study file. Set `STUDY = "configs/ablations/<file>.yaml"` in cell 1.

- **Inputs:** `neurovision-code` and `neurovision-data`. Add `neurovision-stimuli` too if the study needs a feature cache
  that isn't built yet, or attach the Step 2 output, which already contains the caches in `emb/`.
- The results zip is named `<study>_results.zip`.

---

# Step 4: EEG architectures

Use `kaggle/neurovision_study.ipynb`. Cell 1 is already set to `configs/ablations/step4_architectures.yaml`, `SEEDS = [42]`.

- **Inputs:** `neurovision-code` (newest version), `neurovision-data`, and a previous Step 3 / 3b output (for `emb/b32q`).
- **Settings:** GPU T4 and **Internet ON**. The GNN encoder needs `torch_geometric` and `mne`, which the notebook installs.
- **Runs:** 4 (conformer, eegnet, eegnet_lr1e-3, gnn_conformer), about 3–4 h. The GNN is the slowest.
- **If one variant fails,** the others still run. Its error is saved as `results/step4_architectures/<run>.error.txt`.
