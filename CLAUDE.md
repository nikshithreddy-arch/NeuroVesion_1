# CLAUDE.md — NeuroVision

## 1. Project Summary
- **Title:** *A Controlled Study of EEG-to-Image Retrieval under Concept-Held-Out Evaluation on THINGS-EEG2*
- **Scope:** Within-subject, concept-held-out EEG-to-image retrieval on THINGS-EEG2 Subject 01 over a fixed 200-image gallery (`d=512` unit hypersphere, stimulus-masked symmetric InfoNCE).
- **Status:** Complete 7-page `IEEEtran` journal draft (must stay `<= 8` pages), awaiting mentor review (A. Shilpa Gupta). Open decision: submit as-is to a conference, or extend to Subjects 02–05 / 02–10 for a journal.

## 2. Repository Map
- `paper/main.tex` — Root `IEEEtran` document (`[journal]`): author block, Data and Code Availability, AI-disclosure Acknowledgment, bibliography.
- `paper/NeuroVision_Section_I_Introduction.tex` — Abstract, Index Terms, Section I.
- `paper/NeuroVision_Section_II_Related_Work.tex` — Section II.
- `paper/NeuroVision_Section_III_Dataset_Problem.tex` — Section III (Table I).
- `paper/NeuroVision_Section_IV_Methodology.tex` — Section IV (inputs Fig. 1 TikZ).
- `paper/NeuroVision_Section_V_Experimental_Protocol.tex` — Section V (Tables II, III).
- `paper/NeuroVision_Section_VI_Results.tex` — Section VI (Tables IV, V, Fig. 2). Defines `\ms{mean}{sd}` and `\best{mean}{sd}` table macros.
- `paper/NeuroVision_Section_VII_Discussion.tex` — Section VII (Discussion and Limitations).
- `paper/NeuroVision_Section_IX_Conclusion.tex` — Section VIII Conclusion (filename says IX; there is no VIII file).
- `paper/references.bib` — 15 BibTeX references.
- `paper/figures/fig_neurovision_pipeline_tikz.tex` — TikZ source for Fig. 1, `\input` directly into Section IV (7.16 in wide).
- `paper/figures/fig_repeat_scaling.pdf` — Fig. 2.
- `results/phase3_final/master_runs.csv` — Canonical 24-run metrics, `best_epoch`, checkpoint SHA-256 hashes.
- `results/phase3_final/phase3_repeat_curve.csv` — Repeat-scaling data, `k in {1,2,5,10,20,40}`.
- `results/phase3_final/reproducibility_manifest.json` — Run provenance, environment, hashes.
- `../1.local_archive/NeuroVision_IEEE_Overleaf.zip` — Upload bundle for Overleaf.
- Training / preprocessing / evaluation scripts and config files: UNKNOWN – fill in (inspect repo).

## 3. Commands
- **Compile the paper (WSL; needs TeX Live — see Gotchas):**
  `cd paper && latexmk -pdf -interaction=nonstopmode main.tex`
- **Rebuild the Overleaf zip (from repo root):**
  `python3 -c 'import zipfile, pathlib; p=pathlib.Path("paper"); z=zipfile.ZipFile("../1.local_archive/NeuroVision_IEEE_Overleaf.zip","w",zipfile.ZIP_DEFLATED); [z.write(f, f.relative_to(p)) for f in p.rglob("*") if f.is_file() and f.suffix in {".tex",".bib",".pdf"} and f.name != "main.pdf"]'`
- **Regenerate Tables IV/V and the 4 table-derived Section VI numbers from the CSVs (repo root):**
  `python3 scripts/generate_paper_tables.py` (dry-run diff), `--check` (exit 1 on drift), `--write` (rewrite `NeuroVision_Section_VI_Results.tex`). Rewrites only those cells and numbers.
- **Audit every paper/notes result number against the CSVs (read-only; exit 0 = 0 mismatches):**
  `python3 scripts/audit_paper_numbers.py --archive ../1.local_archive`
- **Preprocess THINGS-EEG2:** UNKNOWN – fill in
- **Train a configuration:** UNKNOWN – fill in
- **Evaluate checkpoints / repeat curves:** UNKNOWN – fill in

## 4. Environment and Data
- **Phase 3 training:** Kaggle NVIDIA Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0 (VERIFY against `reproducibility_manifest.json`).
- **Local:** WSL, Python 3.12 in `../.venv`.
- **Key libraries:** `torch`, `torch_geometric` (required for A3), `mne`. Full list: VERIFY `requirements.txt`.
- **Dataset:** THINGS-EEG2 `sub-01`, 63 channels, 250 Hz after resampling, epochs `[-0.1, 0.8)` s (`T=225`). Data path and file format: UNKNOWN – fill in.

## 5. Phase 3 Configurations (8 configs x 3 seeds = 24 runs)
- `C0` (`C0_conformer_anchor`): EEGConformer; fused DINOv2 ViT-S/14 (384-D) + CLIP ViT-B/32 (512-D) = 896-D target; linear image head (`LN -> Linear(512)`); automatic Ledoit–Wolf MVNN. Config: UNKNOWN.
- `A1` (`A1_eegnet`): encoder -> EEGNet (dropout 0.25). Config: UNKNOWN.
- `A3` (`A3_gnn_conformer`): encoder -> GNN-Conformer (k=6 Euclidean k-NN electrode graph, 2 residual GATv2 layers, 4-layer Transformer). Config: UNKNOWN.
- `B1` (`B1_clip_only`): visual target -> CLIP only (512-D). Config: UNKNOWN.
- `B2` (`B2_dino_only`): visual target -> DINOv2 only (384-D). Config: UNKNOWN.
- `C2` (`C2_mlp_head`): image head -> MLP (`LN -> 1024 -> GELU -> Drop(0.2) -> Linear(512)`). Config: UNKNOWN.
- `D2` (`D2_mvnn_fixed_005`): MVNN shrinkage -> fixed lambda = 0.05. Config: UNKNOWN.
- `D3` (`D3_no_mvnn`): MVNN disabled. Config: UNKNOWN.

## 6. Fixed Seeds and Protocol Rules
- Seeds: `split_seed=42`, `mvnn_seed=0`, evaluation seed `42`, training seeds `{42, 123, 2026}`.
- Concept-level split: 83 val concepts (830 images, 3,360 trials); 1,571 train concepts (15,710 images, 63,480 trials); 200 disjoint test concepts (200 images, 16,224 trials, 80–84 repeats/image).
- MVNN covariance fit on training trials only (`<= 3000` epochs/session).
- Checkpoint = best validation EEG-to-image MRR (max 60 epochs, patience 15). Test metrics are never used for selection.

## 7. Hard Rules
- **Never** change experimental numbers, metrics, or scientific claims unless explicitly asked. Any number in the paper must trace to `master_runs.csv` or `phase3_repeat_curve.csv`.
- Table values and numbers in the paper must be generated from the result CSVs by script and verified with scripts/audit_paper_numbers.py before any commit; never retype numbers by hand.
- Keep the compiled paper `<= 8` pages (currently 7).
- After any LaTeX edit: recompile, then report errors, overfull boxes, and page count.
- **Never** leak test data into training, MVNN estimation, or checkpoint selection.
- Keep claims hedged as in the current paper ("suggestive", "plausible explanation", "consistent with"); do not strengthen them.
- Ask before deleting files or rewriting whole sections.

## 8. Known Gotchas
- **No LaTeX in WSL by default.** Install: `sudo apt install latexmk texlive-latex-extra texlive-publishers texlive-science texlive-fonts-recommended` (`texlive-publishers` provides `IEEEtran`).
- **`torch_geometric` missing on Kaggle:** 3 initial A3 attempts failed before epoch 1 until installed; exact version not recorded.
- **`master_runs.csv` schema:** columns `variant` and `training_seed` (not `config_id` / `seed`); no wall-clock duration column. Epochs actually trained = `min(best_epoch + 15, 60)`.
- **Trial counts** exceed the nominal 4 train / 80 test repeats because all valid raw BIDS epochs were kept (80–84 test repeats/image).
- **Fig. 1 line breaks:** the TikZ figure compiles with the paper's own fonts, which are wider than expected. Keep the manual line breaks in the Encoder and Image Projection Head boxes; check for wrapped lines after any edit.

## 9. More Detail
- Full history, design rationale, and to-dos: read `docs/project_notes.md` only when needed.