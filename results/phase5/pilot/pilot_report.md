# Phase 5 pilot report: PASS

- generated: 2026-12-19T20:52:49Z
- phase5-frozen resolves to `1c328310cad21da3979f1cc1f6d864252e2f2221`
- sub-01 / B1 / seed 42 through run_phase5.py. Wrapper-equivalence check only: never analysed.

## Gates

| Gate | Result | Detail |
|---|---|---|
| cache gate: section 4.6 hashes, recorded indexing guard and b32q provenance (64 images), shapes and N, metadata identical to b32q | PASS | h14final and h14b11mean OK |
| run complete and valid | PASS | /kaggle/working/results/phase5/pilot/sub-01/B1_clip_only_s42 |
| preprocessing manifest (structure, commit, versions, 83 Phase 4 validation concepts) | PASS | val-concept sha256 f30773abf132114a2bb9774b5532772e60117318404ca7acd7e4f35297040424 |
| trial counts 63,480 / 3,360 / 16,224 | PASS | {'train_trials': 63480, 'val_trials': 3360, 'test_trials': 16224}  |
| 8 *_meta.csv match the Phase 3 SHA-256 (raw or LF->CRLF) | PASS | mismatch none |
| code, run type, environment, config = B1, b32q cache and eval-script hashes | PASS | commit 1c328310cad21da3979f1cc1f6d864252e2f2221, Batch, pins OK |
| signal-averaged R@1 (%) within ±2.0 of Phase 3 B1 seed 42 (18.5) | PASS | 18.5 (Δ +0) |
| best validation MRR within ±0.01 of Phase 3 B1 seed 42 (0.125729) | PASS | 0.125729 (Δ +0) |

## Reported (not gating)

| Item | Value |
|---|---|
| processed data | 24/24 processed files byte-identical to Phase 4 (the pilot's rebuild; sub-01's B1 and C0 used the Phase 3 data) |
| preprocessing resume history | built once; 0/0 restores of the persisted files verified, 0/0 rebuilds byte-identical |
| sig_avg_r1 | 18.5 (Phase 3: 18.5) |
| sig_avg_r5 | 49.5 (Phase 3: 49.5) |
| sig_avg_r10 | 65.5 (Phase 3: 65.5) |
| sig_avg_mrr | 0.347077 (Phase 3: 0.347077) |
| emb_avg_e2i_r1 | 19.5 (Phase 3: 19.5) |
| one_repeat_k1_r1 | 4.6 (Phase 3: 4.6) |
| all_trials_e2i_r1 | 4.4132 (Phase 3: 4.4132) |
| best_val_mrr | 0.125729 (Phase 3: 0.125729) |
| best_epoch | 29 (Phase 3: 29) |
| wall clock | 37.5 min |

PILOT: PASS

Next: `git tag -a phase5-go 1c328310cad21da3979f1cc1f6d864252e2f2221 -m 'pilot passed'` and `git push origin phase5-go`.
