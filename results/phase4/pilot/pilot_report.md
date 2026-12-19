# Phase 4 pilot report: PASS

- generated: 2026-12-16T06:47:35Z
- phase4-frozen resolves to `ce7a717e91a7037a2e668cff3ab0ee9849f54dad`; run commit `ce7a717e91a7037a2e668cff3ab0ee9849f54dad`
- Kaggle run type: Batch; GPU: Tesla T4 (driver 580.178.04)
- Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700; numpy 2.1.3, scipy 1.16.3, pandas 2.3.3, PyYAML 6.0.3, mne 1.13.2, torch_geometric 2.8.1

## Gates

| Gate | Result | Detail |
|---|---|---|
| run complete and valid | PASS | results/phase4/pilot/sub-01/C0_conformer_anchor_s42 |
| preprocessing manifest | PASS | results/phase4/pilot/sub-01/preprocessing_manifest.json |
| code, run type, environment, cache and eval-script hashes | PASS | commit ce7a717e91a7037a2e668cff3ab0ee9849f54dad, Batch, pins OK |
| trial counts 63,480 / 3,360 / 16,224 | PASS | {'train_trials': 63480, 'val_trials': 3360, 'test_trials': 16224} [] |
| 8 *_meta.csv match the Phase 3 manifest SHA-256 (raw or LF->CRLF) | PASS | 8 matched after LF->CRLF |
| identical 83 validation concepts | PASS | 83 concepts, sha256 f30773abf132114a2bb9774b5532772e60117318404ca7acd7e4f35297040424 (identical by construction: the 4 train meta CSVs equal Phase 3's) |
| config equals Phase 3 apart from allow-listed paths | PASS | differs only in ['dataset.bids_root', 'dataset.embeddings_dir', 'dataset.processed_dir', 'dataset.stimuli_dir', 'dataset.stimuli_tsv', 'dataset.test_images_dir', 'dataset.training_images_dir', 'dataset.training_zip', 'eeg_model.ch_names', 'retrieval.results_dir', 'training.checkpoint_dir'] |
| signal-averaged R@1 within ±2.0 pp of Phase 3 (27.50%) | PASS | 27.50% (Δ +0.00 pp) |
| best validation MRR within ±0.01 of Phase 3 (0.13362) | PASS | 0.13363 (Δ +0.00000) |

## Reported (not gating)

| Item | Value |
|---|---|
| best epoch | 57 (Phase 3: 57) |
| sig_avg_r1 | 27.5 (Phase 3: 27.5) |
| sig_avg_r5 | 61.0 (Phase 3: 61.0) |
| sig_avg_r10 | 72.5 (Phase 3: 72.5) |
| sig_avg_mrr | 0.419585 (Phase 3: 0.419585) |
| emb_avg_e2i_r1 | 23.5 (Phase 3: 23.5) |
| one_repeat_k1_r1 | 5.1 (Phase 3: 5.1) |
| all_trials_e2i_r1 | 5.2083 (Phase 3: 5.2145) |
| best_val_mrr | 0.133626 (Phase 3: 0.133624) |
| checkpoint SHA-256 equal to Phase 3 | False (8ff6488b3dbf80a6f4b55ea4b4716e7cdb978e195b9da64291229f0360b13010) |
| epochs trained / wall clock | 60 / 50.3 min |
| preprocessing timings (s) | {"ses-01": {"download": 115.3, "build": 81.1}, "ses-02": {"download": 97.7, "build": 74.2}, "ses-03": {"download": 156.1, "build": 64.8}, "ses-04": {"download": 85.6, "build": 70.5}, "total": 767.7} |
| preprocessing resume history | built once; 1/1 restores of the persisted files verified, 0/0 rebuilds byte-identical |

PILOT: PASS

Next: tag `phase4-go` on `ce7a717e91a7037a2e668cff3ab0ee9849f54dad` and push it (git tag -a phase4-go ce7a717e91a7037a2e668cff3ab0ee9849f54dad -m 'pilot passed'; git push origin phase4-go).
