# NeuroVision Phase 3 manuscript drafting package

Files:
- `NeuroVision_Section_III_Dataset_Problem.tex` — Section III draft.
- `NeuroVision_Section_V_Experimental_Protocol.tex` — Section V draft.
- `NeuroVision_Sections_III_V_draft.tex` — combined draft.
- `phase3_reproducibility_manifest.corrected.json` — reconstructed common environment and per-run provenance manifest.
- `PHASE3_COMPLETION_REPORT.md` — completion/audit report.

LaTeX requirements: the fragments use `amsmath`, `amssymb`, `booktabs`, and `array`. Include them in an IEEEtran manuscript with `\input{...}` in the appropriate section order. Section V refers forward to `sec:method`, which should be defined by Section IV.

Before submission, replace the dataset citation placeholder with the verified THINGS-EEG2 bibliographic entry, and reconcile the manuscript with the final Section IV architecture descriptions and Section VI results.
- `NeuroVision_Sections_III_V_preview.pdf` — IEEEtran layout check only; it contains a temporary placeholder Section IV so the cross-reference compiles and is not a complete paper or submission PDF.
