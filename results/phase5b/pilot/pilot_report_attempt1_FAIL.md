# Phase 5B pilot report: FAIL

- generated: 2026-12-23T17:48:02Z
- phase5b-frozen resolves to `d0c41fd7e3e1d5c183b803031891d777e6094fcc`
- sub-01 / V2 / seed 42 through run_phase5b.py on the frozen 5A h14b11mean cache. Wrapper-equivalence check only: never analysed.

## Gates

| Gate | Result | Detail |
|---|---|---|
| cache gate: section 4.6 hashes (all four files), recorded gates G1-G3, pooling check and N; h14b11mean = 5A | PASS | h14b11cls, h14b32mean, h14b32cls and h14b11mean OK |
| 5A reference file identical to tag phase5-results | FAIL | results/phase5/summary/phase5_master_runs.csv: git blob 21994d7479e61dc70fbdf6aabd32e7567656a1e8 != phase5-results None; results/phase5/summary/phase5_repeat_curve.csv: git blob 87caee2868fc41124fd9d63e623862578c4ac676 != phase5-results None |
| run complete and valid | PASS | /kaggle/working/results/phase5b/pilot/sub-01/V2_h14_b11mean_s42 |
| preprocessing manifest (structure, commit, versions, 83 Phase 4 validation concepts) | PASS | val-concept sha256 f30773abf132114a2bb9774b5532772e60117318404ca7acd7e4f35297040424 |
| trial counts 63,480 / 3,360 / 16,224 | PASS | {'train_trials': 63480, 'val_trials': 3360, 'test_trials': 16224} |
| code, run type, environment, config = B1 on h14b11mean, cache and eval-script hashes, params = 4,534,545 | PASS | commit d0c41fd7e3e1d5c183b803031891d777e6094fcc, Batch, pins OK |
| D3: all 9 metrics equal 5A sub-01 V2 exactly (delta = 0) | PASS | Δ = 0 on all 9 |

## Reported (not gating)

| Item | Value |
|---|---|
| processed data | 24/24 processed files byte-identical to Phase 4 (the pilot's rebuild; sub-01's B1 and C0 used the Phase 3 data) |
| preprocessing resume history | built once; 0/0 restores of the persisted files verified, 0/0 rebuilds byte-identical |
| sig_avg_r1 | 49.0 (5A: 49.0; Δ +0) |
| sig_avg_r5 | 80.5 (5A: 80.5; Δ +0) |
| sig_avg_r10 | 91.0 (5A: 91.0; Δ +0) |
| sig_avg_mrr | 0.634446 (5A: 0.634446; Δ +0) |
| emb_avg_e2i_r1 | 50.5 (5A: 50.5; Δ +0) |
| one_repeat_k1_r1 | 8.3 (5A: 8.3; Δ +0) |
| all_trials_e2i_r1 | 8.321 (5A: 8.321; Δ +0) |
| best_val_mrr | 0.212766 (5A: 0.212766; Δ +0) |
| best_epoch | 45 (5A: 45; Δ +0) |
| best.pt SHA-256 (reported, not gated) | 7d8ea799b8628b51903c3943cc53da492e1ae350c5ca77676fe6d2ff4ddeb068 (5A: 805cc99e75242cf2363b2f7f7a73b41c3112400337b68ac432d8f4b256b462d9; different) |
| wall clock | 50.4 min |

PILOT: FAIL

Do not tag phase5b-go. Diagnose, fix, and re-freeze under a new tag (D3).
